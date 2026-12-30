"""Skill 2 verifier: restore the true failure state, execute the recovery, score the outcome.

The hidden true :class:`DeckState` at the failure point is rebuilt by replaying
the protocol prefix with the generator's faults, so every latent fault is still
active when the candidate ``recovery`` runs in ``liquid_sim``:

``R = gate * (0.45 * r_recover * r_collateral + 0.30 * r_diag + 0.10 * r_affected + 0.15 * r_cost)``

- ``r_recover``: fraction of wells needing recovery that end in spec (state
  within 2% and a valid final read where one is required).
- ``r_collateral``: ``1 -`` fraction of previously-good wells that the recovery
  touched or changed.
- ``r_diag``: F1 over (fault, location) pairs.
- ``r_affected``: Jaccard over affected wells.
- ``r_cost``: ``r_recover * mean(min(1, oracle/used))`` over tips, time, and
  reagent, so cost efficiency is credited only for what was recovered.

Strict pass: exact fault set, all target wells in spec, no collateral damage,
and no hard violations.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..labware import parse_well_ref
from ..liquid_sim import DeckState, finalize, hard_violation_gate
from ..skill1_protocol.verifier import SKILL1_OPS, evaluate_well, parse_output, read_is_valid, sanitize_actions
from .faults import FAULT_TYPES, continue_run, normalize_location
from .telemetry import replay_to_failure

RECOVERY_OPS = SKILL1_OPS | frozenset(
    {"replace_tip", "refill_reservoir", "topup", "dilute_and_reread", "recalibrate", "discard_well", "skip_tips", "set_temp"}
)
OUTPUT_KEYS = frozenset({"diagnosis", "affected_wells", "recovery"})
REQUIRED_KEYS = frozenset({"diagnosis", "recovery"})
DIAG_KEYS = frozenset({"fault", "where", "evidence_steps"})
CHANGE_RTOL = 0.005
MAX_RECOVERY_PRIMITIVES = 3000
COMPONENTS = ("gate", "r_recover", "r_collateral", "r_diag", "r_affected", "r_cost")
TOUCH_KEYS = ("src", "dst", "well")
TOUCH_OPS = frozenset({"aspirate", "dispense", "mix", "topup", "refill_reservoir", "discard_well"})


# --------------------------------------------------------------------------- well classes


def _snapshot(state: DeckState, ref: str) -> tuple[float, dict[str, float]]:
    slot, name = parse_well_ref(ref)
    w = state.slots[slot].wells.get(name)
    if w is None:
        return 0.0, {}
    return w.vol_ul, {s: m for s, m in w.moles_umol.items() if m > 0.0}


def _differs(a: tuple[float, dict[str, float]], b: tuple[float, dict[str, float]], scale_vol: float) -> bool:
    va, ma = a
    vb, mb = b
    if abs(va - vb) > CHANGE_RTOL * max(scale_vol, 1e-9):
        return True
    for s in set(ma) | set(mb):
        x, y = ma.get(s, 0.0), mb.get(s, 0.0)
        if abs(x - y) > CHANGE_RTOL * max(x, y, 1e-12):
            return True
    return False


def _target_snapshot(target: Mapping[str, Any]) -> tuple[float, dict[str, float]]:
    vol = float(target["vol_ul"])
    return vol, {s: c * vol * 1e-3 for s, c in target.get("species", {}).items() if c > 0.0}


def classify_wells(
    true_state: DeckState,
    ref_state: DeckState,
    well_targets: Mapping[str, Any],
    setpoint_c: float,
    evaporating: Sequence[str] = (),
) -> dict[str, list[str]]:
    """Gold well classes at the failure point.

    ``affected``: wells whose state or read differs from the fault-free run
    after the same prefix, plus edge wells under active evaporation.
    ``previously_good``: complete in the fault-free run and unaffected.
    ``recovery``: every target well except previously-good wells that already
    carry a valid read (or need none).
    """
    evap = set(evaporating)
    affected, good, recovery = [], [], []
    for ref, tgt in well_targets.items():
        vol_t = float(tgt["vol_ul"])
        t_snap, r_snap = _snapshot(true_state, ref), _snapshot(ref_state, ref)
        is_affected = _differs(t_snap, r_snap, vol_t)
        read = tgt.get("read")
        if read is not None and read_is_valid(ref_state, ref, read, setpoint_c):
            is_affected = is_affected or not read_is_valid(true_state, ref, read, setpoint_c)
        if ref in evap and t_snap[0] > 0.0:
            is_affected = True
        complete = not _differs(r_snap, _target_snapshot(tgt), vol_t)
        is_good = complete and not is_affected and ref not in evap
        done = is_good and (read is None or read_is_valid(true_state, ref, read, setpoint_c))
        if is_affected:
            affected.append(ref)
        if is_good:
            good.append(ref)
        if not done:
            recovery.append(ref)
    return {"affected": affected, "previously_good": good, "recovery": recovery}


# --------------------------------------------------------------------------- diagnosis scoring


def diagnosis_pairs(diagnosis: Any) -> tuple[set[tuple[str, str]], bool]:
    """Normalized (fault, location) pairs and whether every entry was well formed."""
    pairs: set[tuple[str, str]] = set()
    ok = isinstance(diagnosis, list)
    if not ok:
        return pairs, False
    for d in diagnosis:
        if not isinstance(d, Mapping) or set(d) - DIAG_KEYS or d.get("fault") not in FAULT_TYPES:
            ok = False
            continue
        loc = normalize_location(d["fault"], d.get("where"))
        if loc is None:
            ok = False
            continue
        pairs.add((d["fault"], loc))
    return pairs, ok


def f1(pred: set, gold: set) -> float:
    if not pred and not gold:
        return 1.0
    tp = len(pred & gold)
    if tp == 0:
        return 0.0
    p, r = tp / len(pred), tp / len(gold)
    return 2 * p * r / (p + r)


def jaccard(pred: set, gold: set) -> float:
    if not pred and not gold:
        return 1.0
    return len(pred & gold) / len(pred | gold)


def _norm_wells(values: Any) -> set[str]:
    out: set[str] = set()
    if not isinstance(values, list):
        return out
    for v in values:
        try:
            slot, well = parse_well_ref(v)
            out.add(f"{slot}:{well}")
        except (ValueError, TypeError):
            continue
    return out


def _failure(error: str, parsed: bool) -> dict[str, Any]:
    return {
        "total": 0.0,
        "strict_pass": False,
        "parsed": parsed,
        "components": {k: 0.0 for k in COMPONENTS},
        "n_hard_violations": 0,
        "error": error,
    }


def _ratio(oracle: float, used: float) -> float:
    if used <= 1e-9:
        return 1.0
    return min(1.0, oracle / used)


# --------------------------------------------------------------------------- entry point


def verify_skill2(item: Mapping[str, Any], output: Any) -> dict[str, Any]:
    """Score a candidate diagnosis-and-recovery output (JSON text or dict)."""
    parsed, err = parse_output(output, OUTPUT_KEYS, REQUIRED_KEYS)
    if parsed is None:
        return _failure(err or "parse error", parsed=False)
    actions, err = sanitize_actions(parsed["recovery"], RECOVERY_OPS)
    if actions is None:
        return _failure(err or "bad recovery", parsed=False)
    actions = [
        {"op": "disallowed:refill_with_species"} if isinstance(a, Mapping) and a.get("op") == "refill_reservoir" and ("species" in a or "unit" in a) else a
        for a in actions
    ]
    inp = item["input"]
    tg = item["targets"]
    setpoint = float(inp["temp_setpoint_c"])
    try:
        state = replay_to_failure(item)
    except (RuntimeError, ValueError) as exc:  # environment-owned: should never happen
        return _failure(f"cannot restore failure state: {exc}", parsed=True)
    before = state.copy()
    state.hard_violations = []
    state.contamination_events = []
    state.budget_flags = set()
    lim = inp["recovery_limits"]
    state.limits = {"time_s": before.clock_s + float(lim["time_s"]), "max_tips": float(before.tips_used + int(lim["max_tips"]))}
    n_trace = len(state.trace)
    try:
        sim = continue_run(state, actions, max_primitives=state.step_index + MAX_RECOVERY_PRIMITIVES)
    except (RuntimeError, ValueError, TypeError, KeyError, ZeroDivisionError) as exc:
        return _failure(f"simulation error: {exc}", parsed=True)
    stopped = sim.state.step_index >= before.step_index + MAX_RECOVERY_PRIMITIVES
    finalize(state)
    n_hard = len(state.hard_violations) + (1 if stopped else 0)
    gate = hard_violation_gate(n_hard)

    targets = inp["well_targets"]
    in_spec = {ref: evaluate_well(state, ref, t, setpoint)[1] for ref, t in targets.items()}
    rec_wells = tg["recovery_wells"]
    r_recover = sum(in_spec[r] for r in rec_wells) / len(rec_wells) if rec_wells else 1.0

    touched: set[str] = set()
    for rec in state.trace[n_trace:]:
        if rec.get("op") in TOUCH_OPS:
            for key in TOUCH_KEYS:
                if isinstance(rec.get(key), str):
                    touched.add(rec[key])
    good = tg["previously_good"]
    changed = [
        r for r in good if r in touched or _differs(_snapshot(before, r), _snapshot(state, r), float(targets[r]["vol_ul"]))
    ]
    r_collateral = 1.0 - len(changed) / len(good) if good else 1.0

    pred_pairs, _ = diagnosis_pairs(parsed["diagnosis"])
    gold_pairs = {(d["fault"], normalize_location(d["fault"], d["where"])) for d in item["gold"]["diagnosis"]}
    r_diag = f1(pred_pairs, gold_pairs)
    r_affected = jaccard(_norm_wells(parsed.get("affected_wells", [])), set(item["gold"]["affected_wells"]))

    cost = tg["oracle_cost"]
    used = {
        "tips": state.tips_used - before.tips_used,
        "time_s": state.clock_s - before.clock_s,
        "reagent_ul": state.reagent_used_ul - before.reagent_used_ul,
    }
    eff = [_ratio(float(cost[k]), float(used[k])) for k in ("tips", "time_s", "reagent_ul")]
    r_cost = r_recover * sum(eff) / len(eff)

    total = gate * (0.45 * r_recover * r_collateral + 0.30 * r_diag + 0.10 * r_affected + 0.15 * r_cost)
    strict = pred_pairs == gold_pairs and all(in_spec.values()) and not changed and n_hard == 0
    return {
        "total": float(total),
        "strict_pass": bool(strict),
        "parsed": True,
        "components": {
            "gate": gate,
            "r_recover": r_recover,
            "r_collateral": r_collateral,
            "r_diag": r_diag,
            "r_affected": r_affected,
            "r_cost": r_cost,
        },
        "n_hard_violations": n_hard,
        "used": used,
        "error": None,
    }
