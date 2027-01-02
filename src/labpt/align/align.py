"""Source-to-IR alignment: the deterministic layer of the cascade.

align(source, ir) matches action-level source steps to IR steps by content and
labels every element pair as entailed, contradicted, missing or hallucinated.
The other public checks (coverage_report, check_vacuity, check_order) and the
score (alignment_score) are computed from the Alignment.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable, Literal, Optional, Union

from .holes import Hole, provenance_ok
from .ir import GLOBAL_OPS, AlignIR, IRStep, SourceStep, segment_source
from .spans import Span, extract_spans
from .units import ABS_TOL, Quantity, comparable, contains, relative_gap

Label = Literal["entailed", "contradicted", "missing", "hallucinated"]
ElemKind = Literal["op", "quantity", "target", "reagent", "hole", "step"]
REL_TOL = 0.05
WEIGHTS = {"op": 1.0, "quantity": 1.0, "target": 1.0, "reagent": 0.5, "step": 1.0}


@dataclass
class Pair:
    kind: ElemKind
    label: Label
    src_step: Optional[int]
    ir_step: Optional[int]
    source: str = ""
    ir: str = ""
    note: str = ""
    assumed: bool = False  # IR value supported by an Assumption, not by the source


@dataclass
class Alignment:
    source: str
    ir: AlignIR
    src_steps: list[SourceStep]
    match: dict[int, int]  # source step -> IR step
    pairs: list[Pair] = field(default_factory=list)
    hole_pairs: list[Pair] = field(default_factory=list)
    order_violations: list[tuple[int, int]] = field(default_factory=list)

    def issues(self) -> list[Pair]:
        return [p for p in self.pairs + self.hole_pairs if p.label != "entailed"]


# ---------------------------------------------------------------- similarity
def _close(a: float, b: float, unit: str) -> bool:
    if a == b:
        return True
    if math.isinf(a) or math.isinf(b):
        return False
    return abs(a - b) <= max(REL_TOL * max(abs(a), abs(b)), ABS_TOL.get(unit, 0.0))


def _qmatch(qs: Quantity, qi: Quantity) -> bool:
    if not comparable(qs, qi):
        return False
    if not qi.is_point:
        # An interval in the IR must restate the source bounds, not just sit inside them.
        return _close(qs.lo, qi.lo, qs.unit) and _close(qs.hi, qi.hi, qs.unit)
    if qs.bound in ("upper", "lower", "range") or not qs.is_point:
        return contains(qs, qi, REL_TOL)
    return relative_gap(qs, qi) <= REL_TOL


def _sim(s: SourceStep, t: IRStep) -> float:
    score = 0.0
    if s.op == t.op:
        score += 1.0
    sq = [x.quantity for x in s.spans if x.kind == "quantity" and x.quantity is not None]
    if sq:
        score += sum(1 for q in sq if any(_qmatch(q, qi) for qi in t.quantities)) / len(sq)
    st = {x.value for x in s.spans if x.kind == "target"}
    if st:
        score += len(st & set(t.targets)) / len(st)
    sr = {x.value for x in s.spans if x.kind == "reagent"}
    if sr:
        score += 0.5 * len(sr & set(t.reagents)) / len(sr)
    return score


def _match_steps(src: list[SourceStep], ir: AlignIR) -> dict[int, int]:
    """Content matching, not position: greedy on similarity with a position tie-break."""
    cands = []
    n, m = len(src), len(ir.steps)
    for i, s in enumerate(src):
        for j, t in enumerate(ir.steps):
            sc = _sim(s, t)
            if sc >= 1.0 or (sc > 0 and s.op == "other"):
                pos = abs(i / max(n, 1) - j / max(m, 1))
                cands.append((sc - 0.25 * pos, i, j))
    cands.sort(key=lambda x: -x[0])
    out: dict[int, int] = {}
    used: set[int] = set()
    for _, i, j in cands:
        if i in out or j in used:
            continue
        out[i] = j
        used.add(j)
    return out


# ---------------------------------------------------------------- conflicts
def steps_conflict(a_targets: set[str], a_op: str, b_targets: set[str], b_op: str) -> bool:
    """Two steps do not commute unless both name targets and the targets are disjoint.

    Global ops (centrifuge, incubate, heat, ...) conflict with everything; a
    step with no named target is conservatively treated as conflicting.
    """
    if a_op in GLOBAL_OPS or b_op in GLOBAL_OPS:
        return True
    if not a_targets or not b_targets:
        return True
    return bool(_expand(a_targets) & _expand(b_targets))


def _expand(targets: set[str]) -> set[str]:
    out = set()
    for t in targets:
        m = re.fullmatch(r"([a-p])(\d+)-([a-p])(\d+)", t)
        if m and m.group(1) == m.group(3):
            for k in range(int(m.group(2)), int(m.group(4)) + 1):
                out.add(f"{m.group(1)}{k}")
        else:
            out.add(t)
    return out


# ---------------------------------------------------------------- align
def align(source: str, ir: AlignIR) -> Alignment:
    spans = extract_spans(source)
    src = segment_source(source, spans)
    match = _match_steps(src, ir)
    al = Alignment(source, ir, src, match)
    all_src_targets = {x.value for x in spans if x.kind == "target"}
    all_src_reagents = {x.value for x in spans if x.kind == "reagent"}
    valid_assumptions = [a for a in ir.assumptions if provenance_ok(a) and a.quantity is not None]
    matched_ir = set(match.values())

    def assumed(j: int, q: Quantity) -> bool:
        return any(comparable(a.quantity, q) and relative_gap(a.quantity, q) <= REL_TOL and a.step in (None, j)
                   for a in valid_assumptions if a.quantity is not None)

    for i, s in enumerate(src):
        j = match.get(i)
        sq = [x for x in s.spans if x.kind == "quantity" and x.quantity is not None]
        stg = [x for x in s.spans if x.kind == "target"]
        srg = [x for x in s.spans if x.kind == "reagent"]
        if j is None:
            al.pairs.append(Pair("step", "missing", i, None, s.text.strip(), "", "no IR step matches"))
            for x in sq:
                al.pairs.append(Pair("quantity", "missing", i, None, x.raw))
            for x in stg:
                al.pairs.append(Pair("target", "missing", i, None, x.raw))
            continue
        t = ir.steps[j]
        al.pairs.append(Pair("op", "entailed" if s.op == t.op or s.op == "other" else "contradicted", i, j, s.op, t.op))
        used_q: set[int] = set()
        hole_timeouts = {h.timeout_s for h in ir.holes if h.step == j and h.timeout_s is not None}
        for x in sq:
            q = x.quantity
            assert q is not None
            hit = next((k for k, qi in enumerate(t.quantities) if k not in used_q and _qmatch(q, qi)), None)
            if hit is not None:
                used_q.add(hit)
                al.pairs.append(Pair("quantity", "entailed", i, j, x.raw, str(t.quantities[hit]),
                                     assumed=bool(q.shorthand)))
                continue
            if q.bound == "upper" and q.dimension == "duration" and any(
                    abs(to - q.hi) <= max(0.5, REL_TOL * q.hi) for to in hole_timeouts):
                al.pairs.append(Pair("quantity", "entailed", i, j, x.raw, "hole timeout"))
                continue
            same_dim = [k for k, qi in enumerate(t.quantities) if k not in used_q and qi.dimension == q.dimension]
            if same_dim:
                used_q.add(same_dim[0])
                al.pairs.append(Pair("quantity", "contradicted", i, j, x.raw, str(t.quantities[same_dim[0]])))
            else:
                al.pairs.append(Pair("quantity", "missing", i, j, x.raw))
        for k, qi in enumerate(t.quantities):
            if k in used_q:
                continue
            if assumed(j, qi):
                al.pairs.append(Pair("quantity", "entailed", i, j, "", str(qi), "assumption", assumed=True))
            else:
                al.pairs.append(Pair("quantity", "hallucinated", i, j, "", str(qi), "no source span or provenance"))
        st = {x.value for x in stg}
        for x in stg:
            al.pairs.append(Pair("target", "entailed" if x.value in t.targets else "missing", i, j, x.raw))
        for tt in t.targets:
            if tt in st:
                continue
            if tt in all_src_targets:
                al.pairs.append(Pair("target", "contradicted", i, j, ", ".join(sorted(st)), tt,
                                     "target belongs to another source step"))
            else:
                al.pairs.append(Pair("target", "hallucinated", i, j, "", tt, "target not in source"))
        # A wrong target replaces the right one: report it once as contradicted.
        sr = {x.value for x in srg}
        for x in srg:
            al.pairs.append(Pair("reagent", "entailed" if x.value in t.reagents else "missing", i, j, x.raw))
        for rr in t.reagents:
            if rr not in sr:
                lab: Label = "contradicted" if rr in all_src_reagents else "hallucinated"
                al.pairs.append(Pair("reagent", lab, i, j, "", rr))
    for j, t in enumerate(ir.steps):
        if j in matched_ir:
            continue
        al.pairs.append(Pair("step", "hallucinated", None, j, "", t.op, "IR step matches no source step"))
        for qi in t.quantities:
            if not assumed(j, qi):
                al.pairs.append(Pair("quantity", "hallucinated", None, j, "", str(qi)))
        for tt in t.targets:
            if tt not in all_src_targets:
                al.pairs.append(Pair("target", "hallucinated", None, j, "", tt))
    _align_holes(al, spans, src)
    al.order_violations = _order_violations(al)
    return al


def _hole_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower().strip())


def _align_holes(al: Alignment, spans: list[Span], src: list[SourceStep]) -> None:
    src_holes = [x for x in spans if x.kind == "hole"]
    used: set[int] = set()
    for x in src_holes:
        hit = None
        for k, h in enumerate(al.ir.holes):
            if k in used or h.kind != x.value:
                continue
            a, b = _hole_text(h.raw), _hole_text(x.raw)
            if a and (a in b or b in a):
                hit = k
                break
        if hit is None:
            al.hole_pairs.append(Pair("hole", "missing", None, None, x.raw, "", f"{x.value} hole dropped"))
            continue
        used.add(hit)
        h = al.ir.holes[hit]
        if h.kind == "endpoint" and not h.sensor_obligation and not any(
                provenance_ok(a) for a in h.assumptions):
            al.hole_pairs.append(Pair("hole", "contradicted", None, h.step, x.raw, h.raw,
                                      "endpoint hole without sensor obligation"))
        else:
            al.hole_pairs.append(Pair("hole", "entailed", None, h.step, x.raw, h.raw))
    for k, h in enumerate(al.ir.holes):
        if k not in used:
            al.hole_pairs.append(Pair("hole", "hallucinated", None, h.step, "", h.raw, "hole with no source phrase"))


def _order_violations(al: Alignment) -> list[tuple[int, int]]:
    items = sorted(al.match.items())
    out = []
    for a in range(len(items)):
        for b in range(a + 1, len(items)):
            (i1, j1), (i2, j2) = items[a], items[b]
            if j1 < j2:
                continue
            s1, s2 = al.src_steps[i1], al.src_steps[i2]
            t1 = {x.value for x in s1.spans if x.kind == "target"} | set(al.ir.steps[j1].targets)
            t2 = {x.value for x in s2.spans if x.kind == "target"} | set(al.ir.steps[j2].targets)
            if steps_conflict(t1, s1.op, t2, s2.op):
                out.append((i1, i2))
    return out


# ---------------------------------------------------------------- reports
@dataclass
class CoverageReport:
    source_spans: int
    source_covered: int
    ir_numbers: int
    ir_numbers_supported: int
    uncovered_source: list[str]
    unsupported_ir: list[str]

    @property
    def source_coverage(self) -> float:
        return self.source_covered / self.source_spans if self.source_spans else 1.0

    @property
    def ir_support(self) -> float:
        return self.ir_numbers_supported / self.ir_numbers if self.ir_numbers else 1.0

    @property
    def complete(self) -> bool:
        return not self.uncovered_source and not self.unsupported_ir


def coverage_report(al: Alignment) -> CoverageReport:
    src_pairs = [p for p in al.pairs + al.hole_pairs if p.source and p.kind in ("quantity", "target", "hole")]
    unc = [p.source for p in src_pairs if p.label != "entailed"]
    irq = [p for p in al.pairs if p.kind == "quantity" and p.ir and p.ir != "hole timeout"]
    uns = [p.ir for p in irq if p.label == "hallucinated"]
    return CoverageReport(len(src_pairs), len(src_pairs) - len(unc), len(irq), len(irq) - len(uns), unc, uns)


@dataclass
class VacuityReport:
    vacuous: bool
    reasons: list[str]


def check_vacuity(ir: AlignIR, source: str) -> VacuityReport:
    reasons = []
    src = segment_source(source)
    if not ir.steps:
        reasons.append("empty plan")
    elif src and len(ir.steps) < 0.5 * len(src):
        reasons.append(f"truncated: {len(ir.steps)} IR steps for {len(src)} source steps")
    src_q = sum(1 for s in src for x in s.spans if x.kind == "quantity")
    if ir.steps and src_q >= 2 and not ir.numbers():
        reasons.append("source has quantities, IR has none")
    if ir.steps and all(not s.quantities and not s.targets and not s.reagents for s in ir.steps) and src_q:
        reasons.append("IR steps carry no content")
    return VacuityReport(bool(reasons), reasons)


@dataclass
class OrderReport:
    ok: bool
    violations: list[tuple[int, int]]


def check_order(source: str, ir: AlignIR, al: Optional[Alignment] = None) -> OrderReport:
    al = al or align(source, ir)
    return OrderReport(not al.order_violations, list(al.order_violations))


# ---------------------------------------------------------------- pair verdicts
@dataclass
class Verdict:
    label: Label
    confidence: float
    backend: str


def verify_pair(source_text: str, ir_step: IRStep, backend: Union[str, Callable[[str, str], Verdict]] = "deterministic",
                holes: tuple[Hole, ...] = ()) -> Verdict:
    """Judge one source step against one IR step.

    The deterministic backend runs the same element checks as align() on the
    pair and returns the worst label (hallucinated > contradicted > missing >
    entailed). A callable backend (the small verifier) takes the source text
    and the rendered IR step.
    """
    from .ir import render_step
    if callable(backend):
        return backend(source_text, render_step(ir_step, 0, holes))
    one = AlignIR([ir_step], list(holes), [])
    al = align(source_text, one)
    labels = [p.label for p in al.pairs + al.hole_pairs]
    for lab in ("contradicted", "hallucinated", "missing"):
        if lab in labels:
            n_bad = sum(1 for x in labels if x != "entailed")
            return Verdict(lab, min(1.0, 0.6 + 0.1 * n_bad), "deterministic")  # type: ignore[arg-type]
    return Verdict("entailed", 0.9 if labels else 0.5, "deterministic")


# ---------------------------------------------------------------- score
@dataclass
class AlignmentScore:
    F: float
    A: float
    fab: float
    vacuous: bool
    order_ok: bool
    n_issues: int
    assumed_fraction: float
    details: dict

    @property
    def faithful(self) -> bool:
        return not self.vacuous and self.order_ok and self.n_issues == 0


def alignment_score(source: str, ir: AlignIR, al: Optional[Alignment] = None) -> AlignmentScore:
    al = al or align(source, ir)
    vac = check_vacuity(ir, source)
    tot = good = 0.0
    assumed = 0
    for p in al.pairs:
        w = WEIGHTS.get(p.kind, 1.0)
        if p.assumed and p.label == "entailed":
            assumed += 1
            continue  # assumptions are scored separately from source facts
        tot += w
        if p.label == "entailed":
            good += w
    F = good / tot if tot else (0.0 if not ir.steps else 1.0)
    hp = al.hole_pairs
    tp = sum(1 for p in hp if p.label == "entailed")
    n_src = sum(1 for p in hp if p.source)
    n_ir = len(ir.holes)
    if n_src == 0 and n_ir == 0:
        A = 1.0
    else:
        prec = tp / n_ir if n_ir else 0.0
        rec = tp / n_src if n_src else 0.0
        A = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    nums = [p for p in al.pairs if p.kind == "quantity" and p.ir and p.ir != "hole timeout"]
    fab = sum(1 for p in nums if p.label == "hallucinated") / max(1, len(nums))
    issues = al.issues()
    n_q = sum(1 for p in al.pairs if p.kind == "quantity")
    return AlignmentScore(F, A, fab, vac.vacuous, not al.order_violations, len(issues),
                          assumed / max(1, n_q),
                          {"vacuity": vac.reasons, "order_violations": al.order_violations,
                           "issues": [(p.kind, p.label, p.source, p.ir, p.note) for p in issues]})


_RENDERED_QTY_RE = re.compile(r"(?:\[(\S+), (\S+)\]|(\S+)) (\S+)")
_RENDERED_HOLE_RE = re.compile(r"(tacit|judgment|endpoint)\(([^)]*)\)")
_UNIT_TO_DIM = {
    "nL": "volume",
    "s": "duration",
    "mCel": "temperature",
    "mg": "mass",
    "mM": "concentration",
    "mg/mL": "concentration",
    "%": "concentration",
    "x": "concentration",
    "rpm": "speed",
    "xg": "speed",
    "1": "count",
}


def parse_rendered_step(text: str, *, include_holes: bool = False) -> tuple[Optional[IRStep], tuple[Hole, ...]]:
    """Rebuild an (IRStep, holes) pair from the rendered form used in pairs_*.jsonl."""
    from .holes import sensor_for

    raw = (text or "").strip()
    if not raw or raw == "(none)":
        return None, ()
    parts = [p.strip() for p in raw.split("|")]
    if ":" not in parts[0]:
        return None, ()
    op = parts[0].split(":", 1)[1].strip()
    st = IRStep(op)
    holes: list[Hole] = []
    for p in parts[1:]:
        if "=" not in p:
            continue
        k, v = p.split("=", 1)
        k = k.strip()
        if k == "quantities":
            for q in v.split("; "):
                m = _RENDERED_QTY_RE.fullmatch(q.strip())
                if not m:
                    continue
                lo = float(m.group(1) or m.group(3))
                hi = float(m.group(2) or m.group(3))
                unit = m.group(4)
                dim = _UNIT_TO_DIM.get(unit, "count")
                bound = "point" if lo == hi else ("lower" if math.isinf(hi) else "range")
                st.quantities.append(Quantity(dim, unit, lo, hi, bound))  # type: ignore[arg-type]
        elif k == "targets":
            st.targets = [x.strip() for x in v.split(",") if x.strip()]
        elif k == "reagents":
            st.reagents = [x.strip() for x in v.split(",") if x.strip()]
        elif k == "holes" and include_holes:
            for hm in _RENDERED_HOLE_RE.finditer(v):
                hkind, hraw = hm.group(1), hm.group(2).strip()
                so = sensor_for(hraw) if hkind == "endpoint" else None
                holes.append(Hole(hkind, hraw, sensor_obligation=so, step=0))  # type: ignore[arg-type]
    return st, tuple(holes)


def deterministic_pair_label(row: dict, *, include_holes: bool = False) -> Label:
    """Tier-1 deterministic label for a (source, ir) pair row."""
    from .ir import from_dict

    if row.get("_step"):
        step = from_dict({"steps": [row["_step"]]}).steps[0]
        holes: tuple[Hole, ...] = ()
    else:
        step, holes = parse_rendered_step(row.get("ir", ""), include_holes=include_holes)
    if step is None:
        return "missing"
    return verify_pair(row["source"], step, holes=holes).label


def evaluate_deterministic_pairs(rows: list[dict], *, include_holes: bool = False) -> dict:
    """Evaluate tier-1 deterministic verifier on pair rows with the same metrics as train_verifier.py."""
    import time

    from .small_verifier import LABELS as VERIFIER_LABELS

    t0 = time.perf_counter()
    preds = [deterministic_pair_label(r, include_holes=include_holes) for r in rows]
    dt = time.perf_counter() - t0
    gold = [r["label"] for r in rows]
    per: dict[str, dict[str, float | int]] = {}
    for lab in VERIFIER_LABELS:
        tp = sum(1 for g, p in zip(gold, preds) if g == lab and p == lab)
        fp = sum(1 for g, p in zip(gold, preds) if g != lab and p == lab)
        fn = sum(1 for g, p in zip(gold, preds) if g == lab and p != lab)
        per[lab] = {
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "n": sum(1 for g in gold if g == lab),
        }
    by_mut: dict[str, list[int]] = {}
    for r, p in zip(rows, preds):
        d = by_mut.setdefault(r.get("mutation", "?"), [0, 0])
        d[0] += int(p == r["label"])
        d[1] += 1
    return {
        "accuracy": sum(g == p for g, p in zip(gold, preds)) / max(1, len(gold)),
        "per_label": per,
        "acc_by_mutation": {k: v[0] / v[1] for k, v in by_mut.items()},
        "n_by_mutation": {k: v[1] for k, v in by_mut.items()},
        "n": len(rows),
        "ms_per_pair": 1000.0 * dt / max(1, len(rows)),
        "include_holes": include_holes,
    }
