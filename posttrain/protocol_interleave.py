"""Multi-protocol interleaved DAG scheduling with explicit time padding, and trajectory export.

A single wet-lab protocol keeps the robot arm idle most of the time: incubations,
centrifugation and thermocycling dominate wall clock while hands-on liquid handling is a
few minutes. This module turns several protocols into one resource-constrained DAG and
interleaves them on a shared timeline and deck:

* every protocol step becomes ``active`` arm work and/or an instrument ``hold`` with
  ``load`` / ``unload`` arm transports;
* **tight-window** holds (substrate stop, trypsinization, heat shock, fixation, quench,
  lysis, enzymatic digestion, "immediately") are scheduled as one coupled zero-slack
  segment, and the arm is *reserved* for ``pad_s`` before the hold ends so it is idle and
  positioned when the window closes (pre-step reservation padding);
* **ramp** padding (centrifuge spin-up/down, thermocycler lid/ramp, heat block preheat)
  extends the instrument occupancy; **equilibration** padding (thaw / pre-warm) is a bench
  hold that needs no arm;
* **flexible** holds (4 C, overnight, RT blocking) may be unloaded late, up to
  ``flex_max_wait_s``, which is what lets other protocols use the arm meanwhile;
* the deck has a fixed number of labware slots; a protocol is admitted only when its slots
  are free and releases them when its last step ends.

The output is a time-ordered event trajectory (JSON-serializable, schema
``protocol-trajectory/v1``) plus metrics: makespan, serial makespan, speed-up, arm
utilization, padding seconds and tight-window violations. ``check_trajectory`` re-verifies
capacity, precedence, coupling windows and deck limits independently of the scheduler.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import heapq
import math
import re
from typing import Any, Mapping, Sequence

try:  # package import
    from . import protocol_density as pdens
except ImportError:  # pragma: no cover - flat import when used as a script
    import protocol_density as pdens  # type: ignore[no-redef]

TRAJECTORY_SCHEMA = "protocol-trajectory/v1"
INF = math.inf

DEFAULT_CAPACITIES: dict[str, float] = {
    "arm": 1, "incubator": 2, "centrifuge": 1, "thermocycler": 1, "plate_reader": 1, "shaker": 1,
    "heat_block": 1, "cold_block": 2, "washer": 1, "hotplate_stirrer": 2, "furnace": 1, "microscope": 1,
    "deck": INF, "bench": INF, "fridge": INF,
}
# Default hold durations (s) when a passive step names an instrument but no explicit time.
DEFAULT_HOLD_SECONDS: dict[str, float] = {
    "centrifuge": 300.0, "thermocycler": 5400.0, "incubator": 1800.0, "plate_reader": 120.0,
    "shaker": 900.0, "heat_block": 600.0, "cold_block": 600.0, "washer": 180.0, "deck": 600.0,
    "hotplate_stirrer": 3600.0, "furnace": 7200.0, "microscope": 300.0, "fridge": 3600.0,
}
RAMP_PADDING_SECONDS: dict[str, float] = {
    "centrifuge": 120.0, "thermocycler": 300.0, "heat_block": 300.0, "furnace": 1800.0, "hotplate_stirrer": 300.0,
}
_TRANSPORTED = {"incubator", "centrifuge", "thermocycler", "plate_reader", "shaker", "heat_block", "cold_block",
                "washer", "furnace", "microscope", "fridge"}

_INSTRUMENT_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("centrifuge", re.compile(r"\b(centrifug\w*|spin|spun|spinning)\b|\b\d+\s*(x|\u00d7)\s?g\b|\brpm\b", re.I)),
    ("thermocycler", re.compile(r"\b(pcr|qpcr|rt-?pcr|thermocycl\w*|thermal cycl\w*|\d+\s*cycles)\b", re.I)),
    ("plate_reader", re.compile(r"\b(plate reader|absorbance|fluorescence|luminescence|read (at|the plate)|OD\s?\d{3}|\d{3}\s?nm)\b", re.I)),
    ("washer", re.compile(r"\bplate washer\b", re.I)),
    ("furnace", re.compile(r"\b(furnace|calcin\w*|sinter\w*)\b", re.I)),
    ("hotplate_stirrer", re.compile(r"\b(reflux\w*|stir\w*)\b", re.I)),
    ("shaker", re.compile(r"\b(shak\w*|rock\w*|rotat\w*|orbital)\b", re.I)),
    ("microscope", re.compile(r"\b(microscop\w*|imag(e|ing))\b", re.I)),
    ("heat_block", re.compile(r"\b(heat block|heating block|water bath|boil\w*|9[0-9]\s?\u00b0\s?C|heat\w*)\b", re.I)),
    ("cold_block", re.compile(r"\b(on ice|4\s?\u00b0\s?C)\b", re.I)),
    ("incubator", re.compile(r"\b(incubat\w*|culture\w*|grow\w*)\b", re.I)),
    ("deck", re.compile(r"\b(room temperature|RT|stand|leave|let|dry|air[- ]dry|block\w*|wait|overnight|settle)\b", re.I)),
)


def detect_instrument(step: str) -> str | None:
    for name, rx in _INSTRUMENT_RULES:
        if rx.search(step):
            if name == "incubator" and re.search(r"\b(room temperature|RT)\b", step, re.I):
                return "deck"
            return name
    return None


@dataclass
class Op:
    """One schedulable unit of a protocol."""

    protocol_id: str
    index: int  # position in the protocol chain
    step_index: int
    kind: str  # "active" | "load" | "hold" | "unload"
    resource: str
    duration_s: float
    text: str
    max_wait_s: float | None = None  # max gap after predecessor end (None = unbounded)
    min_wait_s: float = 0.0
    pad_class: str | None = None  # "tight_window" | "ramp" | "equilibration" | "flexible_hold"
    pad_rules: tuple[str, ...] = ()
    ramp_pad_s: float = 0.0
    reserve_arm_before_end_s: float = 0.0  # tight-window pre-reservation on the arm
    duration_assumed: bool = False

    @property
    def uid(self) -> str:
        return f"{self.protocol_id}#{self.index}"


@dataclass
class ProtocolGraph:
    protocol_id: str
    ops: list[Op]
    deck_slots: int = 2
    source_steps: list[str] = field(default_factory=list)
    depends_on: tuple[str, ...] = ()  # cross-protocol DAG edges: start only after these finish

    @property
    def active_seconds(self) -> float:
        return sum(o.duration_s for o in self.ops if o.resource == "arm")


def build_protocol_graph(
    protocol_id: str,
    steps: Sequence[str | Mapping[str, Any]],
    *,
    active_step_seconds: float = 20.0,
    transport_seconds: float = 15.0,
    tight_pad_seconds: float = 60.0,
    flex_max_wait_s: float = 3600.0,
    deck_slots: int = 2,
    max_hold_seconds: float = 48 * 3600.0,
    depends_on: Sequence[str] = (),
) -> ProtocolGraph:
    """Convert natural-language (or ``{"type": ...}``) steps into a chain DAG of ops."""
    texts = [_step_text(s) for s in steps if _step_text(s).strip()]
    ops: list[Op] = []

    def add(**kw: Any) -> Op:
        op = Op(protocol_id=protocol_id, index=len(ops), **kw)
        ops.append(op)
        return op

    tight_next = False
    for si, text in enumerate(texts):
        body = re.sub(r"^\s*(?:step\s*)?\d+(?:\.\d+)*[.)]?\s+", "", text)
        prof = pdens.classify_time_padding(body)
        nxt = pdens.classify_time_padding(texts[si + 1]) if si + 1 < len(texts) else None
        step_tight = bool(prof.tight_window) or bool(nxt and nxt.tight_window and "substrate_stop" in nxt.tight_window)
        verbs = pdens._ACTIVE_RE.hits(body)
        hands_on = [v for v in verbs if not pdens._is_passive_form(v)]
        instrument = detect_instrument(body)
        durs = [d for d in pdens.durations_seconds(body)]
        passive = bool(pdens._PASSIVE_RE.search(body) or pdens._PCR_RE.search(body) or instrument == "plate_reader")
        equilibrate = "reagent_equilibration" in prof.ramp
        if instrument == "cold_block" and pdens._OVERNIGHT_RE.search(body):
            instrument = "fridge"
        if equilibrate and not durs and instrument in {"cold_block", "deck", "incubator"}:
            instrument = None
        has_hold = bool(passive and instrument)
        has_active = bool(hands_on) or not has_hold

        def emit_active() -> None:
            nonlocal tight_next
            n = max(1, len(hands_on))
            reps = re.search(r"\b(\d+)\s*(?:times|x)\b|\b(twice|thrice)\b", body, re.I)
            if reps and re.search(r"\b(wash|rinse)", body, re.I):
                n_rep = {"twice": 2, "thrice": 3}.get((reps.group(2) or "").lower()) or int(reps.group(1) or 1)
                n = max(n, min(n_rep, 20))
            add(step_index=si, kind="active", resource="arm", duration_s=n * active_step_seconds, text=body,
                max_wait_s=0.0 if tight_next else None,
                pad_class="tight_window" if tight_next else None)
            tight_next = False

        def emit_hold() -> None:
            nonlocal tight_next
            assert instrument is not None
            hold = sum(durs)
            cyc = pdens._CYCLES_RE.search(body)
            if cyc and len(durs) >= 2:
                hold = sum(durs) * max(1, min(int(next(g for g in cyc.groups() if g)), 100))
            assumed = hold <= 0
            if assumed:
                hold = DEFAULT_HOLD_SECONDS.get(instrument, 600.0)
                if instrument == "centrifuge" and re.search(r"\b(briefly|brief|pulse|quick)\b", body, re.I):
                    hold = 30.0
            hold = min(hold, max_hold_seconds)
            ramp = RAMP_PADDING_SECONDS.get(instrument, 0.0)
            flexible = bool(prof.flexible_hold) and not step_tight
            pad_class = "tight_window" if step_tight else ("ramp" if ramp else ("flexible_hold" if flexible else None))
            rules = tuple(prof.tight_window + prof.ramp + prof.flexible_hold)
            moved = instrument in _TRANSPORTED
            first_wait = 0.0 if tight_next else None
            if moved:
                add(step_index=si, kind="load", resource="arm", duration_s=transport_seconds,
                    text=f"load -> {instrument}", max_wait_s=0.0 if step_tight else first_wait,
                    pad_class="tight_window" if (step_tight or tight_next) else None)
            add(step_index=si, kind="hold", resource=instrument, duration_s=hold + ramp, text=body,
                max_wait_s=0.0 if (moved or step_tight) else first_wait, pad_class=pad_class, pad_rules=rules,
                ramp_pad_s=ramp, reserve_arm_before_end_s=tight_pad_seconds if step_tight else 0.0,
                duration_assumed=assumed)
            if moved:
                add(step_index=si, kind="unload", resource="arm", duration_s=transport_seconds,
                    text=f"unload <- {instrument}", max_wait_s=0.0 if step_tight else flex_max_wait_s,
                    pad_class="tight_window" if step_tight else pad_class)
            tight_next = step_tight

        if equilibrate and not durs:
            add(step_index=si, kind="hold", resource="bench", duration_s=pdens.DEFAULT_PADDING_SECONDS["reagent_equilibration"],
                text=f"equilibrate: {body}", pad_class="equilibration", pad_rules=("reagent_equilibration",),
                ramp_pad_s=pdens.DEFAULT_PADDING_SECONDS["reagent_equilibration"])
        # Within one step, emit the hands-on part and the instrument hold in textual order
        # ("Centrifuge, then transfer the supernatant" -> hold first).
        hold_first = has_hold and has_active and _first_pos(_PASSIVE_POS_RE, body) < _first_pos(_HANDS_ON_POS_RE, body)
        if hold_first:
            emit_hold()
            emit_active()
        else:
            if has_active:
                emit_active()
            if has_hold:
                emit_hold()
    if not ops:
        raise ValueError(f"protocol {protocol_id!r} has no schedulable steps")
    return ProtocolGraph(protocol_id=protocol_id, ops=ops, deck_slots=deck_slots, source_steps=texts,
                         depends_on=tuple(depends_on))


_PASSIVE_POS_RE = re.compile(r"\b(incubat\w*|centrifug\w*|spin|spun|shak\w*|stir\w*|reflux\w*|heat\w*|boil\w*|cool\w*|"
                             r"chill\w*|dry|dried|run (the )?pcr|thermocycl\w*|block\w*|digest\w*|wait|stand|leave)\b", re.I)
_HANDS_ON_POS_RE = re.compile(r"\b(add\w*|transfer\w*|aspirat\w*|dispens\w*|pipett\w*|remov\w*|discard\w*|resuspend\w*|"
                              r"wash\w*|rins\w*|mix\w*|vortex\w*|collect\w*|decant\w*|load\w*|dilut\w*|place|seal\w*)\b", re.I)


def _first_pos(rx: re.Pattern[str], text: str) -> int:
    m = rx.search(text)
    return m.start() if m else 10**9


def _step_text(step: str | Mapping[str, Any]) -> str:
    if isinstance(step, str):
        return step
    if isinstance(step, Mapping):
        if "text" in step:
            return str(step["text"])
        typ = str(step.get("type", step.get("op", step.get("action", "step"))))
        rest = ", ".join(f"{k}={v}" for k, v in step.items() if k not in {"type", "op", "action"})
        if typ in {"incubate", "delay"}:
            t = step.get("time", step.get("minutes", step.get("duration_s")))
            unit = step.get("time_unit", "s" if "duration_s" in step else "min")
            temp = step.get("temperature", step.get("temp_c"))
            at = f"at {temp} \u00b0C " if temp is not None else ""
            return f"incubate {at}for {t} {unit}"
        return f"{typ} {rest}".strip()
    return str(step)


# ---------------------------------------------------------------------------
# Resource timelines
# ---------------------------------------------------------------------------


class _Timeline:
    def __init__(self, capacity: float) -> None:
        self.capacity = capacity
        self.intervals: list[tuple[float, float]] = []

    def load_at(self, s: float, e: float) -> int:
        """Max concurrent usage within [s, e)."""
        pts = [(a, 1) for a, b in self.intervals if a < e and b > s] + [(b, -1) for a, b in self.intervals if a < e and b > s]
        cur = sum(1 for a, b in self.intervals if a <= s < b)
        best = cur
        for t, d in sorted(p for p in pts if s < p[0] < e):
            cur += d
            best = max(best, cur)
        return best

    def free(self, s: float, e: float) -> bool:
        if self.capacity == INF or e <= s:
            return True
        return self.load_at(s, e) < self.capacity

    def add(self, s: float, e: float) -> None:
        if e > s:
            self.intervals.append((s, e))

    def boundaries(self, after: float) -> list[float]:
        return sorted({b for _, b in self.intervals if b > after} | {a for a, _ in self.intervals if a > after})


@dataclass
class Event:
    t_start: float
    t_end: float
    protocol_id: str
    op_index: int
    step_index: int
    kind: str  # active | load | hold | unload | padding
    resource: str
    text: str
    pad_class: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Trajectory:
    trajectory_id: str
    protocol_ids: list[str]
    events: list[Event]
    metrics: dict[str, Any]
    capacities: dict[str, float]
    deck_slots: int

    def to_dict(self, *, include_text: bool = True) -> dict[str, Any]:
        d = {
            "schema": TRAJECTORY_SCHEMA, "trajectory_id": self.trajectory_id, "protocol_ids": self.protocol_ids,
            "time_unit": "s", "deck_slots": self.deck_slots,
            "capacities": {k: (None if v == INF else v) for k, v in self.capacities.items()},
            "events": [e.to_dict() for e in self.events], "metrics": self.metrics,
        }
        if include_text:
            d["text"] = render_trajectory_text(self)
        return d


def _segments(ops: Sequence[Op]) -> list[list[Op]]:
    """Split a chain into coupled segments: a new segment starts at an op with unbounded wait."""
    segs: list[list[Op]] = []
    for op in ops:
        if not segs or op.max_wait_s is None:
            segs.append([op])
        else:
            segs[-1].append(op)
    return segs


def _place_segment(seg: Sequence[Op], ready: float, tl: Mapping[str, _Timeline], horizon_iters: int = 4000) -> list[tuple[Op, float, float]] | None:
    """Earliest placement of a coupled segment at or after ``ready``."""
    cands = [ready]
    seen: set[float] = set()
    iters = 0
    while cands and iters < horizon_iters:
        iters += 1
        t0 = heapq.heappop(cands) if len(cands) > 1 else cands.pop()
        if t0 in seen:
            continue
        seen.add(t0)
        placed: list[tuple[Op, float, float]] = []
        prev_end = None
        ok = True
        for k, op in enumerate(seg):
            lo = t0 if k == 0 else prev_end + op.min_wait_s
            hi = lo if k == 0 else (prev_end + op.max_wait_s if op.max_wait_s is not None else INF)
            start = _earliest_in_window(op, lo, hi, tl)
            if start is None:
                ok = False
                break
            placed.append((op, start, start + op.duration_s))
            prev_end = start + op.duration_s
        if ok:
            return placed
        nxt = set()
        for r in {o.resource for o in seg} | {"arm"}:
            nxt.update(tl[r].boundaries(t0))
        for b in nxt:
            if b not in seen:
                heapq.heappush(cands, b)
        if not cands:
            heapq.heappush(cands, t0 + 1.0)
    return None


def _earliest_in_window(op: Op, lo: float, hi: float, tl: Mapping[str, _Timeline]) -> float | None:
    def feasible(s: float) -> bool:
        e = s + op.duration_s
        if not tl[op.resource].free(s, e):
            return False
        if op.reserve_arm_before_end_s > 0 and not tl["arm"].free(max(s, e - op.reserve_arm_before_end_s), e):
            return False
        return True

    if feasible(lo):
        return lo
    if hi <= lo:
        return None
    for b in tl[op.resource].boundaries(lo) + (tl["arm"].boundaries(lo) if op.reserve_arm_before_end_s else []):
        for s in (b, b - op.duration_s + op.reserve_arm_before_end_s if op.reserve_arm_before_end_s else b):
            if lo <= s <= hi and feasible(s):
                return s
    return None


def schedule_interleaved(
    graphs: Sequence[ProtocolGraph],
    *,
    capacities: Mapping[str, float] | None = None,
    deck_slots: int = 6,
    trajectory_id: str = "traj",
    interleave: bool = True,
) -> Trajectory:
    """List-schedule several protocol graphs on shared resources and a finite deck.

    ``interleave=False`` runs protocols strictly one after another (serial baseline).
    """
    caps = dict(DEFAULT_CAPACITIES)
    caps.update(capacities or {})
    for g in graphs:
        for op in g.ops:
            caps.setdefault(op.resource, 1)
        unknown = [d for d in g.depends_on if d not in {h.protocol_id for h in graphs}]
        if unknown:
            raise ValueError(f"protocol {g.protocol_id} depends on unknown protocols {unknown}")
        if g.deck_slots > deck_slots:
            raise ValueError(f"protocol {g.protocol_id} needs {g.deck_slots} deck slots > deck capacity {deck_slots}")
    tl = {r: _Timeline(c) for r, c in caps.items()}
    events: list[Event] = []
    segs = {g.protocol_id: _segments(g.ops) for g in graphs}
    order = [g.protocol_id for g in graphs]
    gmap = {g.protocol_id: g for g in graphs}
    next_seg = {p: 0 for p in order}
    ready = {p: 0.0 for p in order}
    admitted: dict[str, float] = {}
    finished: dict[str, float] = {}
    deck_release: list[tuple[float, int]] = []  # (time, slots)
    used_slots = 0
    # latest release time consumed so far: slots freed by popping a release are only
    # available from that time on, so no later admission may start before it
    deck_clock = 0.0
    remaining = {p: sum(o.duration_s for o in gmap[p].ops) for p in order}
    serial_clock = 0.0

    def deck_free_at(slots: int, t: float) -> float:
        nonlocal used_slots
        rel = sorted(deck_release)
        free = deck_slots - used_slots
        cur = t
        for rt, s in rel:
            if free >= slots:
                break
            if rt > cur:
                cur = rt
            free += s
        return cur if free >= slots else INF

    while len(finished) < len(order):
        # candidates: admitted unfinished protocols + next admissible protocol(s)
        cands = []
        for p in order:
            if p in finished:
                continue
            if p not in admitted:
                deps = gmap[p].depends_on
                if any(d not in finished for d in deps if d in gmap):
                    continue
                if deps:
                    ready[p] = max([ready[p]] + [finished[d] for d in deps if d in finished])
                if not interleave and len(admitted) > len(finished):
                    continue
                if not interleave:
                    ready[p] = max(ready[p], serial_clock)
                t_deck = deck_free_at(gmap[p].deck_slots, ready[p])
                if t_deck == INF:
                    continue
                seg = segs[p][next_seg[p]]
                tight = any(o.pad_class == "tight_window" for o in seg)
                cands.append((max(ready[p], t_deck, deck_clock), 0 if tight else 1, -remaining[p], order.index(p), p, True))
                if not interleave:
                    break
            else:
                seg = segs[p][next_seg[p]]
                tight = any(o.pad_class == "tight_window" for o in seg)
                cands.append((ready[p], 0 if tight else 1, -remaining[p], order.index(p), p, False))
        if not cands:
            # release deck at the earliest finished time
            if deck_release:
                deck_release.sort()
                rt, s = deck_release.pop(0)
                used_slots -= s
                deck_clock = max(deck_clock, rt)
                continue
            raise RuntimeError("scheduler stalled (cyclic depends_on?)")
        cands.sort()
        t_ready, _, _, _, p, admit = cands[0]
        if admit:
            # release deck slots of protocols finished by t_ready
            deck_release.sort()
            while deck_release and (deck_slots - used_slots) < gmap[p].deck_slots:
                rt, s = deck_release.pop(0)
                used_slots -= s
                deck_clock = max(deck_clock, rt)
            t_ready = max(t_ready, deck_clock)
            used_slots += gmap[p].deck_slots
            admitted[p] = t_ready
        seg = segs[p][next_seg[p]]
        placed = _place_segment(seg, t_ready, tl)
        if placed is None:
            raise RuntimeError(f"could not place segment of {p} starting at op {seg[0].index}")
        for op, s, e in placed:
            tl[op.resource].add(s, e)
            events.append(Event(s, e, p, op.index, op.step_index, op.kind, op.resource, op.text, op.pad_class))
            if op.reserve_arm_before_end_s > 0:
                ps = max(s, e - op.reserve_arm_before_end_s)
                tl["arm"].add(ps, e)
                events.append(Event(ps, e, p, op.index, op.step_index, "padding", "arm",
                                    f"reserve arm before tight window closes ({', '.join(op.pad_rules) or 'tight'})", "tight_window"))
            remaining[p] -= op.duration_s
        ready[p] = placed[-1][2]
        next_seg[p] += 1
        if next_seg[p] >= len(segs[p]):
            finished[p] = ready[p]
            deck_release.append((ready[p], gmap[p].deck_slots))
            serial_clock = max(serial_clock, ready[p])
    events.sort(key=lambda e: (e.t_start, e.t_end, e.protocol_id, e.op_index))
    metrics = _metrics(graphs, events, admitted, finished)
    return Trajectory(trajectory_id, order, events, metrics, caps, deck_slots)


def _metrics(graphs: Sequence[ProtocolGraph], events: Sequence[Event], admitted: Mapping[str, float], finished: Mapping[str, float]) -> dict[str, Any]:
    t0 = min((e.t_start for e in events), default=0.0)
    makespan = max((e.t_end for e in events), default=0.0) - t0
    arm_work = sum(e.t_end - e.t_start for e in events if e.resource == "arm" and e.kind != "padding")
    arm_pad = sum(e.t_end - e.t_start for e in events if e.kind == "padding")
    ramp = sum(o.ramp_pad_s for g in graphs for o in g.ops)
    per = {}
    for g in graphs:
        dur = finished[g.protocol_id] - admitted[g.protocol_id]
        per[g.protocol_id] = {"start_s": admitted[g.protocol_id], "end_s": finished[g.protocol_id],
                              "span_s": dur, "active_s": g.active_seconds,
                              "duty_cycle": round(g.active_seconds / dur, 4) if dur > 0 else None}
    return {
        "n_protocols": len(graphs), "n_events": len(events), "makespan_s": round(makespan, 1),
        "arm_work_s": round(arm_work, 1), "arm_reservation_padding_s": round(arm_pad, 1),
        "arm_utilization": round(arm_work / makespan, 4) if makespan else None,
        "instrument_ramp_padding_s": round(ramp, 1),
        "n_tight_window_holds": sum(1 for g in graphs for o in g.ops if o.kind == "hold" and o.pad_class == "tight_window"),
        "n_assumed_durations": sum(1 for g in graphs for o in g.ops if o.duration_assumed),
        "per_protocol": per,
    }


def compare_serial_vs_interleaved(graphs: Sequence[ProtocolGraph], **kw: Any) -> dict[str, Any]:
    inter = schedule_interleaved(graphs, interleave=True, **kw)
    serial = schedule_interleaved(graphs, interleave=False, **kw)
    m_i, m_s = inter.metrics["makespan_s"], serial.metrics["makespan_s"]
    return {"interleaved": inter, "serial": serial, "serial_makespan_s": m_s, "interleaved_makespan_s": m_i,
            "speedup": round(m_s / m_i, 3) if m_i else None,
            "arm_utilization_serial": serial.metrics["arm_utilization"],
            "arm_utilization_interleaved": inter.metrics["arm_utilization"]}


# ---------------------------------------------------------------------------
# Verification & rendering
# ---------------------------------------------------------------------------


def check_trajectory(traj: Trajectory, graphs: Sequence[ProtocolGraph], eps: float = 1e-6) -> list[str]:
    """Independent re-verification. Returns a list of violation messages (empty = valid).

    Resource bindings are checked against the graph: every event must sit on the resource its
    op requires (``op.resource``; ``arm`` for padding), so capacity cannot be dodged by
    relabeling work onto an infinite-capacity resource.
    """
    errs: list[str] = []
    by_res: dict[str, list[Event]] = {}
    for e in traj.events:
        by_res.setdefault(e.resource, []).append(e)
    for r, evs in by_res.items():
        cap = traj.capacities.get(r, 1)
        if cap == INF:
            continue
        pts = sorted([(e.t_start, 1) for e in evs] + [(e.t_end, -1) for e in evs], key=lambda x: (x[0], x[1]))
        cur = 0
        for t, d in pts:
            cur += d
            if cur > cap + eps:
                errs.append(f"capacity exceeded on {r} at t={t} ({cur}>{cap})")
                break
    main = {(e.protocol_id, e.op_index): e for e in traj.events if e.kind != "padding"}
    for e in traj.events:
        if e.kind == "padding" and e.resource != "arm":
            errs.append(f"resource mismatch {e.protocol_id}#{e.op_index} (padding on {e.resource}, requires arm)")
    for g in graphs:
        prev_end = None
        for op in g.ops:
            ev = main.get((g.protocol_id, op.index))
            if ev is None:
                errs.append(f"missing op {op.uid}")
                continue
            if ev.resource != op.resource:
                errs.append(f"resource mismatch {op.uid} (event on {ev.resource}, op requires {op.resource})")
            if abs((ev.t_end - ev.t_start) - op.duration_s) > eps:
                errs.append(f"duration mismatch {op.uid}")
            if prev_end is not None:
                gap = ev.t_start - prev_end
                if gap < op.min_wait_s - eps:
                    errs.append(f"precedence/min_wait violated at {op.uid} (gap {gap})")
                if op.max_wait_s is not None and gap > op.max_wait_s + eps:
                    errs.append(f"tight window violated at {op.uid} (gap {gap:.1f}s > {op.max_wait_s}s)")
            prev_end = ev.t_end
    by_proto = {
        g.protocol_id: [e for e in traj.events if e.protocol_id == g.protocol_id]
        for g in graphs
    }
    first = {pid: min(e.t_start for e in evs) for pid, evs in by_proto.items() if evs}
    last = {pid: max(e.t_end for e in evs) for pid, evs in by_proto.items() if evs}
    for g in graphs:
        if g.protocol_id not in first:
            continue
        for d in g.depends_on:
            if d in last and first[g.protocol_id] < last[d] - eps:
                errs.append(f"dependency violated: {g.protocol_id} starts before {d} ends")
    spans = [
        (first[g.protocol_id], last[g.protocol_id], g.deck_slots)
        for g in graphs
        if g.protocol_id in first
    ]
    pts = sorted([(s, k) for s, _, k in spans] + [(e, -k) for _, e, k in spans], key=lambda x: (x[0], x[1]))
    cur = 0
    for t, d in pts:
        cur += d
        if cur > traj.deck_slots:
            errs.append(f"deck slots exceeded at t={t} ({cur}>{traj.deck_slots})")
            break
    return errs


def _hms(t: float) -> str:
    t = int(round(t))
    return f"{t // 3600:02d}:{(t % 3600) // 60:02d}:{t % 60:02d}"


def render_trajectory_text(traj: Trajectory) -> str:
    """Compact, token-efficient text rendering for sequence-model training."""
    alias = {p: f"P{i + 1}" for i, p in enumerate(traj.protocol_ids)}
    lines = [f"<trajectory id={traj.trajectory_id} protocols={len(traj.protocol_ids)} deck_slots={traj.deck_slots} "
             f"makespan={_hms(traj.metrics['makespan_s'])} arm_util={traj.metrics['arm_utilization']}>"]
    for p in traj.protocol_ids:
        lines.append(f"{alias[p]} = {p}")
    for e in traj.events:
        tag = f" pad={e.pad_class}" if e.pad_class else ""
        lines.append(f"[{_hms(e.t_start)}-{_hms(e.t_end)}] {alias[e.protocol_id]}.s{e.step_index + 1} {e.kind.upper()} {e.resource}{tag} | {e.text}")
    lines.append("</trajectory>")
    return "\n".join(lines)


__all__ = [
    "DEFAULT_CAPACITIES", "DEFAULT_HOLD_SECONDS", "RAMP_PADDING_SECONDS", "TRAJECTORY_SCHEMA", "Event", "Op",
    "ProtocolGraph", "Trajectory", "build_protocol_graph", "check_trajectory", "compare_serial_vs_interleaved",
    "detect_instrument", "render_trajectory_text", "schedule_interleaved",
]
