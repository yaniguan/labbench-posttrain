"""A neutral IR for alignment checks, a deterministic builder and adapters.

The checker never trusts span offsets that an IR declares about itself: they
are kept for display only. Alignment is decided from content (op, canonical
quantities, targets, reagents, holes).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from .defaults import DEFAULTS_VERSION
from .holes import Abstain, Assumption, DefaultTableEntry, Hole, HumanConfirm, SensorCheck, propose_completions
from .spans import Span, extract_spans, normalize_reagent, normalize_target, split_steps
from .units import Quantity, point

GLOBAL_OPS = frozenset({"centrifuge", "incubate", "heat", "cool", "wait", "measure", "stir", "dry", "seal"})


@dataclass
class IRStep:
    op: str
    quantities: list[Quantity] = field(default_factory=list)
    targets: list[str] = field(default_factory=list)
    reagents: list[str] = field(default_factory=list)
    src: Optional[tuple[int, int]] = None  # display only, never trusted
    text: str = ""

    def to_dict(self) -> dict:
        return {"op": self.op, "quantities": [q.to_dict() for q in self.quantities], "targets": list(self.targets),
                "reagents": list(self.reagents), "src": list(self.src) if self.src else None}


@dataclass
class AlignIR:
    steps: list[IRStep] = field(default_factory=list)
    holes: list[Hole] = field(default_factory=list)
    assumptions: list[Assumption] = field(default_factory=list)

    def numbers(self) -> list[tuple[int, Quantity]]:
        return [(i, q) for i, s in enumerate(self.steps) for q in s.quantities]

    def render(self) -> str:
        return "\n".join(render_step(s, i, self.holes) for i, s in enumerate(self.steps))

    def to_dict(self) -> dict:
        return {"steps": [s.to_dict() for s in self.steps],
                "holes": [{"kind": h.kind, "raw": h.raw, "step": h.step, "sensor_obligation": h.sensor_obligation,
                           "timeout_s": h.timeout_s, "assumptions": [_assumption_dict(a) for a in h.assumptions]}
                          for h in self.holes],
                "assumptions": [_assumption_dict(a) for a in self.assumptions]}


def _assumption_dict(a: Assumption) -> dict:
    p = a.provenance
    return {"step": a.step, "quantity": a.quantity.to_dict() if a.quantity else None,
            "provenance": {"type": type(p).__name__, **p.__dict__}}


def render_step(s: IRStep, i: int, holes: Iterable[Hole] = ()) -> str:
    parts = [f"step {i}: {s.op}"]
    if s.quantities:
        parts.append("quantities=" + "; ".join(str(q) for q in s.quantities))
    if s.targets:
        parts.append("targets=" + ", ".join(s.targets))
    if s.reagents:
        parts.append("reagents=" + ", ".join(s.reagents))
    hs = [h for h in holes if h.step == i]
    if hs:
        parts.append("holes=" + ", ".join(f"{h.kind}({h.raw})" for h in hs))
    return " | ".join(parts)


@dataclass
class SourceStep:
    op: str
    start: int
    end: int
    spans: list[Span]
    text: str


def segment_source(text: str, spans: Optional[list[Span]] = None) -> list[SourceStep]:
    """Split the source into action-level steps.

    Each action span opens a step. Non-action spans attach to the nearest
    preceding action in the same clause (or the first action when they come
    before it). Clauses without an action become an "other" step if they hold
    a quantity, target or hole.
    """
    spans = extract_spans(text) if spans is None else spans
    out: list[SourceStep] = []
    for cs, ce in split_steps(text):
        inside = [s for s in spans if s.start >= cs and s.end <= ce]
        acts = [s for s in inside if s.kind == "action"]
        if not acts:
            if any(s.kind in ("quantity", "target", "hole") for s in inside):
                out.append(SourceStep("other", cs, ce, inside, text[cs:ce]))
            continue
        merged: list[Span] = []
        for a in acts:
            if merged and merged[-1].value == a.value:
                continue
            merged.append(a)
        bounds = [a.start for a in merged[1:]] + [ce]
        for k, a in enumerate(merged):
            s0 = cs if k == 0 else a.start
            s1 = bounds[k]
            own = [s for s in inside if s.kind != "action" and s0 <= s.start < s1]
            out.append(SourceStep(a.value, s0, s1, own, text[s0:s1]))
    return out


def build_ir(source: str) -> AlignIR:
    """Deterministic source -> IR builder. Used as gold for mutation tests.

    Shorthand quantities are committed at the table's point default and get an
    Assumption that cites the table. Upper-bound durations next to an endpoint
    become that hole's timeout. Holes get completions only with provenance.
    """
    ir = AlignIR()
    for idx, st in enumerate(segment_source(source)):
        step = IRStep(st.op, src=(st.start, st.end), text=st.text)
        holes_here = [s for s in st.spans if s.kind == "hole"]
        endpoint = next((h for h in holes_here if h.value == "endpoint"), None)
        for sp in st.spans:
            if sp.kind == "quantity" and sp.quantity is not None:
                q = sp.quantity
                if endpoint is not None and q.bound == "upper" and q.dimension == "duration":
                    continue  # becomes the timeout
                if sp.detail.startswith("default:"):
                    key = sp.detail.split(":", 1)[1]
                    pt = Quantity(q.dimension, q.unit, q.point, q.point, "point", raw=q.raw, shorthand=key)  # type: ignore[arg-type]
                    step.quantities.append(pt)
                    ir.assumptions.append(Assumption(pt, DefaultTableEntry(DEFAULTS_VERSION, key), idx))
                else:
                    step.quantities.append(q)
            elif sp.kind == "target" and sp.value not in step.targets:
                step.targets.append(sp.value)
            elif sp.kind == "reagent" and sp.value not in step.reagents:
                step.reagents.append(sp.value)
        for h in holes_here:
            timeout = None
            if h.value == "endpoint":
                ub = [s.quantity for s in st.spans if s.kind == "quantity" and s.quantity is not None
                      and s.quantity.bound == "upper" and s.quantity.dimension == "duration"]
                timeout = ub[0].hi if ub else None
            hole = Hole(h.value, h.raw, h.start, h.end, h.detail or None, timeout, idx)  # type: ignore[arg-type]
            props = propose_completions(hole)
            if isinstance(props, Abstain) and hole.kind == "endpoint":
                # No sensor and no table entry: the endpoint stays open and must be confirmed by a person.
                props = [Assumption(None, HumanConfirm(f"endpoint without sensor: {h.raw}"), idx)]
            if not isinstance(props, Abstain):
                hole = Hole(hole.kind, hole.raw, hole.start, hole.end, hole.sensor_obligation, hole.timeout_s, idx,
                            tuple(props))
            ir.holes.append(hole)
        ir.steps.append(step)
    return ir


def _parse_value_str(v: Any) -> list[Quantity]:
    if isinstance(v, (int, float)):
        return []
    out = []
    for sp in extract_spans(str(v)):
        if sp.kind == "quantity" and sp.quantity is not None:
            q = sp.quantity
            if sp.detail.startswith("default:"):
                q = Quantity(q.dimension, q.unit, q.point, q.point, "point", raw=q.raw, shorthand=q.shorthand)  # type: ignore[arg-type]
            out.append(q)
    return out


def from_actions(actions: Iterable[Any]) -> AlignIR:
    """Adapter for labpt schema.Action lists or dicts with action/params."""
    ir = AlignIR()
    for a in actions:
        if hasattr(a, "action"):
            op, params = a.action, dict(a.params)
        else:
            op, params = a.get("action") or a.get("op"), dict(a.get("params") or {})
        step = IRStep(_map_op(str(op)))
        for k, v in params.items():
            k = str(k).lower()
            vals = v if isinstance(v, list) else [v]
            for val in vals:
                if k in ("temperature_c", "temp_c") and isinstance(val, (int, float)):
                    step.quantities.append(point(float(val), "°c"))
                elif k in ("target", "targets", "well", "wells", "vessel", "dest", "source", "src", "dst",
                           "resource", "location", "plate"):
                    step.targets.append(normalize_target(str(val)))
                elif k in ("reagent", "reagents", "solvent", "buffer"):
                    step.reagents.append(normalize_reagent(str(val)))
                else:
                    step.quantities.extend(_parse_value_str(val))
        ir.steps.append(step)
    return ir


def from_protocol_dag_dict(dag: dict) -> AlignIR:
    """Adapter for the lab-verify / auto-lab ProtocolDAG JSON (nL, s, milli-degC)."""
    ir = AlignIR()
    for n in dag.get("nodes", []):
        step = IRStep(_map_op(str(n.get("op", "other"))))
        if n.get("volume_nl") not in (None, 0):
            v = float(n["volume_nl"])
            step.quantities.append(Quantity("volume", "nL", v, v, "point", f"{v} nL"))
        if n.get("duration_s") not in (None, 0):
            v = float(n["duration_s"])
            step.quantities.append(Quantity("duration", "s", v, v, "point", f"{v} s"))
        if n.get("temp_milli_c") is not None:
            v = float(n["temp_milli_c"])
            step.quantities.append(Quantity("temperature", "mCel", v, v, "point", f"{v} mCel"))
        for wd in n.get("well_deltas", []) or []:
            w = wd.get("well") if isinstance(wd, dict) else None
            if w and normalize_target(str(w).split(":")[-1]) not in step.targets:
                step.targets.append(normalize_target(str(w).split(":")[-1]))
        if n.get("reagent"):
            step.reagents.append(normalize_reagent(str(n["reagent"])))
        ir.steps.append(step)
    return ir


def from_dict(d: dict) -> AlignIR:
    """Generic dict form, the inverse of AlignIR.to_dict."""
    ir = AlignIR()
    for s in d.get("steps", []):
        ir.steps.append(IRStep(str(s.get("op", "other")), [Quantity.from_dict(q) for q in s.get("quantities", [])],
                               [normalize_target(t) for t in s.get("targets", [])],
                               [normalize_reagent(r) for r in s.get("reagents", [])],
                               tuple(s["src"]) if s.get("src") else None))
    for h in d.get("holes", []):
        ir.holes.append(Hole(h["kind"], h.get("raw", ""), step=h.get("step"),
                             sensor_obligation=h.get("sensor_obligation"), timeout_s=h.get("timeout_s"),
                             assumptions=tuple(_assumption_from(a) for a in h.get("assumptions", []))))
    for a in d.get("assumptions", []):
        ir.assumptions.append(_assumption_from(a))
    return ir


def _assumption_from(a: dict) -> Assumption:
    p = a.get("provenance", {})
    t = p.get("type")
    prov = (DefaultTableEntry(p.get("version", ""), p.get("key", "")) if t == "DefaultTableEntry"
            else SensorCheck(p.get("obligation", "")) if t == "SensorCheck" else HumanConfirm(p.get("reason", "")))
    return Assumption(Quantity.from_dict(a["quantity"]) if a.get("quantity") else None, prov, a.get("step"))


_OP_MAP = {"aspirate": "aspirate", "dispense": "dispense", "transfer": "transfer", "mix": "mix", "wash": "wash",
           "incubate": "incubate", "centrifuge": "centrifuge", "spin": "centrifuge", "add": "add", "heat": "heat",
           "cool": "cool", "stir": "stir", "wait": "wait", "delay": "wait", "filter": "filter", "dry": "dry",
           "concentrate": "dry", "dissolve": "dissolve", "measure": "measure", "read": "measure",
           "seal": "seal", "resuspend": "resuspend", "dilute": "dilute", "vortex": "mix", "shake": "mix",
           "reflux": "heat", "quench": "add", "extract": "other", "purify": "other", "degas": "other",
           "crystallize": "other", "pour": "transfer"}


def _map_op(op: str) -> str:
    return _OP_MAP.get(op.lower(), op.lower())


def dumps(ir: AlignIR) -> str:
    return json.dumps(ir.to_dict(), sort_keys=True)
