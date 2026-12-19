"""Reward with a source-alignment term.

R = G * (0.4 F + 0.4 E + 0.2 A) - 0.5 fab, clipped to [-0.5, 1].

G is a hard gate: strict parse, non-vacuous plan, no reordering of
non-commuting steps, plus the external formal (Lean) and simulator flags.
F and A come from the deterministic alignment checker; E is the environment's
end-state match. No learned judge enters this reward by default: a learned
reward model in this repo's PPO-RM run was hacked (see
docs/posttrain/reward_ablation.md).
"""
from __future__ import annotations

from dataclasses import dataclass

from .align import AlignmentScore, alignment_score
from .ir import AlignIR


@dataclass(frozen=True)
class RewardBreakdown:
    total: float
    gate: bool
    F: float
    E: float
    A: float
    fab: float
    reasons: tuple[str, ...]


def protoir_reward(gate_ok: bool, F: float, E: float, A: float, fab: float) -> float:
    g = 1.0 if gate_ok else 0.0
    r = g * (0.4 * F + 0.4 * E + 0.2 * A) - 0.5 * fab
    return max(-0.5, min(1.0, r))


def aligned_reward(source: str, ir: AlignIR, *, E: float = 1.0, parse_ok: bool = True, formal_ok: bool = True,
                   sim_ok: bool = True, score: AlignmentScore | None = None) -> RewardBreakdown:
    sc = score or alignment_score(source, ir)
    reasons = []
    if not parse_ok:
        reasons.append("parse")
    if sc.vacuous:
        reasons.append("vacuous: " + "; ".join(sc.details["vacuity"]))
    if not sc.order_ok:
        reasons.append("order")
    if not formal_ok:
        reasons.append("formal")
    if not sim_ok:
        reasons.append("simulator")
    gate = not reasons
    return RewardBreakdown(protoir_reward(gate, sc.F, E, sc.A, sc.fab), gate, sc.F, E, sc.A, sc.fab, tuple(reasons))
