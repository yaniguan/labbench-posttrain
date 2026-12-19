"""Mutation operators over (source, IR) pairs.

Each operator returns a mutated copy of a faithful IR plus the expected label
of the changed element, or None when the operator does not apply to this IR.
"""
from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from typing import Callable, Optional

from .align import steps_conflict
from .ir import AlignIR
from .units import Quantity

MUTATION_TYPES = ("unit_swap", "scale_amount", "swap_order", "wrong_target", "drop_step", "relabel_resource",
                  "drop_hole", "invent_number", "truncate")
EXPECTED = {"unit_swap": "contradicted", "scale_amount": "contradicted", "swap_order": "contradicted",
            "wrong_target": "contradicted", "drop_step": "missing", "relabel_resource": "hallucinated",
            "drop_hole": "missing", "invent_number": "hallucinated", "truncate": "missing"}


@dataclass
class Mutant:
    kind: str
    ir: AlignIR
    step: Optional[int]
    expected: str
    note: str


def _scaled(q: Quantity, f: float, note: str) -> Quantity:
    lo = q.lo * f
    hi = q.hi * f if q.hi != float("inf") else q.hi
    return Quantity(q.dimension, q.unit, min(lo, hi), max(lo, hi), q.bound, raw=f"{q.raw} [{note}]")


def _pick_quantity(ir: AlignIR, rng: random.Random, dims: tuple[str, ...]) -> Optional[tuple[int, int]]:
    cands = [(i, k) for i, s in enumerate(ir.steps) for k, q in enumerate(s.quantities)
             if q.dimension in dims and q.lo != 0 and not q.shorthand]
    return rng.choice(cands) if cands else None


def unit_swap(ir: AlignIR, rng: random.Random) -> Optional[Mutant]:
    pk = _pick_quantity(ir, rng, ("volume", "mass", "duration"))
    if pk is None:
        return None
    i, k = pk
    m = copy.deepcopy(ir)
    q = m.steps[i].quantities[k]
    f = {"volume": 1000.0, "mass": 1000.0, "duration": 60.0}[q.dimension]
    f = f if rng.random() < 0.5 else 1.0 / f
    m.steps[i].quantities[k] = _scaled(q, f, "unit swap")
    return Mutant("unit_swap", m, i, EXPECTED["unit_swap"], f"x{f:g}")


def scale_amount(ir: AlignIR, rng: random.Random) -> Optional[Mutant]:
    pk = _pick_quantity(ir, rng, ("volume", "mass", "concentration", "duration", "temperature", "speed", "count"))
    if pk is None:
        return None
    i, k = pk
    m = copy.deepcopy(ir)
    f = rng.choice([0.5, 2.0, 3.0, 0.25, 1.5])
    m.steps[i].quantities[k] = _scaled(m.steps[i].quantities[k], f, "scaled")
    return Mutant("scale_amount", m, i, EXPECTED["scale_amount"], f"x{f:g}")


def swap_order(ir: AlignIR, rng: random.Random) -> Optional[Mutant]:
    cands = []
    for i in range(len(ir.steps) - 1):
        a, b = ir.steps[i], ir.steps[i + 1]
        if a.op == b.op and a.quantities == b.quantities and a.targets == b.targets:
            continue  # identical steps: a swap is not observable
        if steps_conflict(set(a.targets), a.op, set(b.targets), b.op):
            cands.append(i)
    if not cands:
        return None
    i = rng.choice(cands)
    m = copy.deepcopy(ir)
    m.steps[i], m.steps[i + 1] = m.steps[i + 1], m.steps[i]
    for h in m.holes:
        if h.step in (i, i + 1):
            object.__setattr__(h, "step", i + 1 if h.step == i else i)
    for a in m.assumptions:
        if a.step in (i, i + 1):
            object.__setattr__(a, "step", i + 1 if a.step == i else i)
    return Mutant("swap_order", m, i, EXPECTED["swap_order"], f"swap {i},{i + 1}")


def _shift_well(w: str) -> Optional[str]:
    import re
    mm = re.fullmatch(r"([a-p])(\d+)", w)
    if not mm:
        return None
    n = int(mm.group(2))
    return f"{mm.group(1)}{n + 1 if n < 12 else n - 1}"


def wrong_target(ir: AlignIR, rng: random.Random) -> Optional[Mutant]:
    all_t = sorted({t for s in ir.steps for t in s.targets})
    cands = [(i, k) for i, s in enumerate(ir.steps) for k, _ in enumerate(s.targets)]
    if not cands:
        return None
    i, k = rng.choice(cands)
    cur = ir.steps[i].targets[k]
    others = [t for t in all_t if t not in ir.steps[i].targets]
    new = rng.choice(others) if others and rng.random() < 0.6 else (_shift_well(cur) or (others[0] if others else None))
    if new is None or new == cur:
        return None
    m = copy.deepcopy(ir)
    m.steps[i].targets[k] = new
    return Mutant("wrong_target", m, i, EXPECTED["wrong_target"], f"{cur}->{new}")


def drop_step(ir: AlignIR, rng: random.Random) -> Optional[Mutant]:
    cands = [i for i, s in enumerate(ir.steps) if s.quantities or s.targets or s.reagents]
    if len(ir.steps) < 2 or not cands:
        return None
    i = rng.choice(cands)
    m = copy.deepcopy(ir)
    del m.steps[i]
    m.holes = [h for h in m.holes if h.step != i]
    for h in m.holes:
        if h.step is not None and h.step > i:
            object.__setattr__(h, "step", h.step - 1)
    m.assumptions = [a for a in m.assumptions if a.step != i]
    for a in m.assumptions:
        if a.step is not None and a.step > i:
            object.__setattr__(a, "step", a.step - 1)
    return Mutant("drop_step", m, i, EXPECTED["drop_step"], f"drop {i}")


def relabel_resource(ir: AlignIR, rng: random.Random) -> Optional[Mutant]:
    if not ir.steps:
        return None
    i = rng.randrange(len(ir.steps))
    m = copy.deepcopy(ir)
    if m.steps[i].targets:
        k = rng.randrange(len(m.steps[i].targets))
        old = m.steps[i].targets[k]
        m.steps[i].targets[k] = "bench"
        if old == "bench":
            return None
    else:
        m.steps[i].targets.append("bench")
    return Mutant("relabel_resource", m, i, EXPECTED["relabel_resource"], "-> bench")


def drop_hole(ir: AlignIR, rng: random.Random) -> Optional[Mutant]:
    if not ir.holes:
        return None
    k = rng.randrange(len(ir.holes))
    m = copy.deepcopy(ir)
    h = m.holes.pop(k)
    return Mutant("drop_hole", m, h.step, EXPECTED["drop_hole"], f"drop {h.kind} {h.raw!r}")


_INVENT = (("duration", "s", (30.0, 60.0, 300.0, 600.0, 3600.0)), ("volume", "nL", (10000.0, 50000.0, 100000.0)),
           ("temperature", "mCel", (37000.0, 65000.0, 95000.0)), ("speed", "rpm", (1000.0, 3000.0, 13000.0)))


def invent_number(ir: AlignIR, rng: random.Random) -> Optional[Mutant]:
    if not ir.steps:
        return None
    i = rng.randrange(len(ir.steps))
    have = {q.dimension for q in ir.steps[i].quantities}
    opts = [x for x in _INVENT if x[0] not in have]
    if not opts:
        return None
    dim, unit, vals = rng.choice(opts)
    v = rng.choice(vals)
    m = copy.deepcopy(ir)
    m.steps[i].quantities.append(Quantity(dim, unit, v, v, "point", raw=f"{v} {unit} [invented]"))  # type: ignore[arg-type]
    return Mutant("invent_number", m, i, EXPECTED["invent_number"], f"+{v:g} {unit}")


def truncate(ir: AlignIR, rng: random.Random) -> Optional[Mutant]:
    n = len(ir.steps)
    if n < 3:
        return None
    keep = rng.randint(max(1, n // 3), n - 2)
    m = copy.deepcopy(ir)
    m.steps = m.steps[:keep]
    m.holes = [h for h in m.holes if h.step is None or h.step < keep]
    m.assumptions = [a for a in m.assumptions if a.step is None or a.step < keep]
    return Mutant("truncate", m, keep, EXPECTED["truncate"], f"keep {keep}/{n}")


OPERATORS: dict[str, Callable[[AlignIR, random.Random], Optional[Mutant]]] = {
    "unit_swap": unit_swap, "scale_amount": scale_amount, "swap_order": swap_order, "wrong_target": wrong_target,
    "drop_step": drop_step, "relabel_resource": relabel_resource, "drop_hole": drop_hole,
    "invent_number": invent_number, "truncate": truncate,
}


def mutate(ir: AlignIR, kind: str, seed: int = 0) -> Optional[Mutant]:
    return OPERATORS[kind](ir, random.Random(seed))
