"""Skill 1 verifier: execute the candidate protocol in ``liquid_sim`` and score the outcome.

``R = gate * r_goal * (0.6 + 0.4 * mean(r_contam, r_precision, r_resource))``

- ``gate = 0.3 ** n_hard_violations`` (time and tip limits included).
- ``r_goal``: mean over target wells of ``exp(-|ln c/c*|/0.05) * exp(-|ln V/V*|/0.05)``
  (buffers use total buffer, ionic strength, and pH; standard curves also need a
  valid absorbance read). A missing well scores 0.
- ``r_contam``: fraction of audited wells holding no unintended species.
- ``r_precision``: ``1 - max(0, mean|eps| - mean|eps_oracle|) / EPS_MAX``.
- ``r_resource``: ``min(1, tips_oracle/tips) * min(1, T_oracle/T)``.

Strict pass: every target within 2% (pH within 0.05), 0 hard violations,
0 contamination, and within the time and tip limits.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from .. import physchem
from ..common.budget import json_extract_strict
from ..labware import get_pipette, parse_well_ref, well_path_length_cm
from ..liquid_sim import READER_A_MAX, DeckState, simulate_actions

TOL_REL = 0.02
TOL_PH = 0.05
SCALE_REL = 0.05
SCALE_PH = 0.1
EPS_MAX = 0.05
READ_ABS_RTOL = 0.01
READ_ABS_ATOL = 0.003
READ_PH_TOL = 0.02
READ_TEMP_TOL_C = 0.5
DILUTED_READ_RANGE = (0.1, 1.5)
MAX_PRIMITIVES = 4000
TRACE_CONC_FLOOR_MM = 1e-9

SKILL1_OPS = frozenset(
    {"pick_up_tip", "aspirate", "dispense", "mix", "drop_tip", "wait", "transfer", "distribute", "read_abs", "read_ph"}
)
COMPONENTS = ("gate", "r_goal", "r_contam", "r_precision", "r_resource")


# --------------------------------------------------------------------------- parsing


def parse_output(output: Any, allowed_keys: frozenset[str], required_keys: frozenset[str]) -> tuple[dict | None, str | None]:
    """Strictly parse a candidate output (text or dict) into a dict with known top-level keys."""
    if isinstance(output, str):
        value, err = json_extract_strict(output)
        if err is not None:
            return None, err
    else:
        value = output
    if not isinstance(value, dict):
        return None, "top-level value must be a JSON object"
    extra = set(value) - allowed_keys
    if extra:
        return None, f"unknown top-level keys {sorted(extra)}"
    missing = required_keys - set(value)
    if missing:
        return None, f"missing top-level keys {sorted(missing)}"
    return value, None


def sanitize_actions(actions: Any, allowed_ops: frozenset[str]) -> tuple[list[Any] | None, str | None]:
    """Replace disallowed ops by a sentinel the simulator counts as an invalid action."""
    if not isinstance(actions, list):
        return None, "actions must be a list"
    out: list[Any] = []
    for a in actions:
        if isinstance(a, Mapping) and a.get("op") not in allowed_ops:
            out.append({"op": f"disallowed:{a.get('op')}"})
        else:
            out.append(a)
    return out, None


# --------------------------------------------------------------------------- well checks


def _ln_term(value: float, target: float, scale: float = SCALE_REL) -> float:
    if value <= 0.0 or target <= 0.0:
        return 0.0
    return math.exp(-abs(math.log(value / target)) / scale)


def _within(value: float, target: float, tol: float = TOL_REL) -> bool:
    return target > 0.0 and value > 0.0 and abs(value / target - 1.0) <= tol


def _well_or_none(state: DeckState, ref: str):
    slot, name = parse_well_ref(ref)
    lw = state.slots.get(slot)
    if lw is None or name not in lw.wells:
        return None, None
    return lw, lw.wells[name]


def true_absorbance(state: DeckState, ref: str, wavelength_nm: float, temp_c: float) -> float:
    """Absorbance of the well's current contents, as the reader model computes it."""
    lw, w = _well_or_none(state, ref)
    if w is None or w.vol_ul <= 1e-9:
        return 0.0
    conc = w.conc_mM()
    ph = physchem.solution_ph(conc, temp_c)
    ionic = physchem.ionic_strength_M(conc)
    return physchem.beer_lambert_abs(conc, well_path_length_cm(lw.spec, w.vol_ul), wavelength_nm, ph, ionic)


def _last_read_record(state: DeckState, ref: str) -> dict[str, Any] | None:
    for rec in reversed(state.trace):
        if rec.get("op") in ("read_abs", "dilute_and_reread") and ref in rec.get("abs_reads", {}):
            return rec
        if rec.get("op") == "read_ph" and ref in rec.get("ph_reads", {}):
            return rec
    return None


def read_is_valid(state: DeckState, ref: str, read_spec: Mapping[str, Any], setpoint_c: float) -> bool:
    """A required read is valid if its last value matches the final contents, unclipped, at the setpoint."""
    rec = _last_read_record(state, ref)
    if rec is None:
        return False
    temps = rec.get("temp_c")
    if temps and abs(float(temps[0]) - setpoint_c) > READ_TEMP_TOL_C:
        return False
    if read_spec.get("kind") == "ph":
        if rec["op"] != "read_ph":
            return False
        lw, w = _well_or_none(state, ref)
        if w is None or w.vol_ul <= 1e-9:
            return False
        return abs(rec["ph_reads"][ref] - physchem.solution_ph(w.conc_mM(), setpoint_c)) <= READ_PH_TOL
    if rec["op"] not in ("read_abs", "dilute_and_reread"):
        return False
    lam = float(rec.get("wavelength_nm", -1.0))
    if abs(lam - float(read_spec["wavelength_nm"])) > 1.0:
        return False
    a_max = state.latent_faults.get("reader_saturation", {}).get("a_max", READER_A_MAX)
    value = float(rec["abs_reads"][ref])
    if value >= a_max - 1e-9:
        return False
    factor = float(rec.get("dilution_factor", 1.0))
    if rec["op"] == "dilute_and_reread" and not DILUTED_READ_RANGE[0] <= value <= DILUTED_READ_RANGE[1]:
        return False
    truth = true_absorbance(state, ref, lam, setpoint_c)
    return abs(value * factor - truth) <= READ_ABS_RTOL * truth + READ_ABS_ATOL


def evaluate_well(
    state: DeckState, ref: str, target: Mapping[str, Any], setpoint_c: float = 25.0
) -> tuple[float, bool]:
    """Return ``(score, in_spec)`` for one target well in the final ``state``."""
    lw, w = _well_or_none(state, ref)
    if w is None or w.discarded or w.vol_ul <= 1e-9:
        return 0.0, False
    v_target = float(target["vol_ul"])
    score = _ln_term(w.vol_ul, v_target)
    ok = _within(w.vol_ul, v_target)
    conc = w.conc_mM()
    if "buffer" in target:
        b = target["buffer"]
        ca, cb = conc.get(b["acid"], 0.0), conc.get(b["base"], 0.0)
        if ca <= 0.0 or cb <= 0.0:
            return 0.0, False
        ionic = physchem.ionic_strength_M(conc)
        ph = physchem.solution_ph(conc, setpoint_c)
        score *= _ln_term(ca + cb, b["total_mM"]) * _ln_term(ionic, b["ionic_M"])
        score *= math.exp(-abs(ph - b["ph"]) / SCALE_PH)
        ok = ok and _within(ca + cb, b["total_mM"]) and _within(ionic, b["ionic_M"]) and abs(ph - b["ph"]) <= TOL_PH
        allowed = set(target.get("intended", [b["acid"], b["base"]]))
        ok = ok and not any(c > TRACE_CONC_FLOOR_MM for s, c in conc.items() if s not in allowed)
    else:
        species = target.get("species", {})
        for s, c_target in species.items():
            c = conc.get(s, 0.0)
            score *= _ln_term(c, c_target)
            ok = ok and _within(c, c_target)
        foreign = any(c > TRACE_CONC_FLOOR_MM for s, c in conc.items() if s not in species)
        if not species and foreign:
            score = 0.0
        ok = ok and not foreign
    read = target.get("read")
    if read is not None:
        read_ok = read_is_valid(state, ref, read, setpoint_c)
        score *= 0.5 + 0.5 * read_ok
        ok = ok and read_ok
    return score, ok


def intended_species(target: Mapping[str, Any]) -> set[str]:
    if "buffer" in target:
        return set(target.get("intended", [target["buffer"]["acid"], target["buffer"]["base"]]))
    return set(target.get("species", {}))


def contamination_audit(state: DeckState, targets: Mapping[str, Mapping[str, Any]]) -> tuple[int, int]:
    """Return ``(n_audited, n_contaminated)`` over target wells and every non-stock well holding liquid."""
    audited = 0
    dirty = 0
    for lw in state.slots.values():
        for name, w in lw.wells.items():
            ref = f"{lw.slot}:{name}"
            if w.is_stock:
                continue
            if ref not in targets and w.vol_ul <= 1e-9 and not w.solutes():
                continue
            audited += 1
            allowed = intended_species(targets[ref]) if ref in targets else set()
            if any(c > TRACE_CONC_FLOOR_MM for s, c in w.conc_mM().items() if s not in allowed):
                dirty += 1
    return audited, dirty


def precision_score(state: DeckState, oracle_eps_mean: float) -> float:
    eps = []
    for rec in state.trace:
        if rec.get("op") != "aspirate" or "vol_requested" not in rec or not rec.get("tip_present", True):
            continue
        spec = get_pipette(state.pipettes[rec["pipette"]].model)
        eps.append(min(abs(spec.error_frac(float(rec["vol_requested"]))), EPS_MAX))
    if not eps:
        return 0.0
    mean = sum(eps) / len(eps)
    return min(1.0, max(0.0, 1.0 - max(0.0, mean - oracle_eps_mean) / EPS_MAX))


def resource_score(tips_used: int, time_s: float, tips_oracle: int, time_oracle: float) -> float:
    r_tips = 1.0 if tips_used <= 0 else min(1.0, tips_oracle / tips_used)
    r_time = 1.0 if time_s <= 0.0 else min(1.0, time_oracle / time_s)
    return r_tips * r_time


def _failure(error: str, parsed: bool) -> dict[str, Any]:
    return {
        "total": 0.0,
        "strict_pass": False,
        "parsed": parsed,
        "components": {k: 0.0 for k in COMPONENTS},
        "n_hard_violations": 0,
        "n_contam": 0,
        "error": error,
    }


# --------------------------------------------------------------------------- entry point


def verify_skill1(item: Mapping[str, Any], output: Any) -> dict[str, Any]:
    """Score a candidate protocol (JSON text or dict) for a Skill 1 item."""
    parsed, err = parse_output(output, frozenset({"actions"}), frozenset({"actions"}))
    if parsed is None:
        return _failure(err or "parse error", parsed=False)
    actions, err = sanitize_actions(parsed["actions"], SKILL1_OPS)
    if actions is None:
        return _failure(err or "bad actions", parsed=False)
    inp = item["input"]
    tg = item["targets"]
    try:
        run = simulate_actions(
            inp["deck"], inp["pipettes"], inp["tipracks"], inp.get("limits") or None, actions, max_primitives=MAX_PRIMITIVES
        )
    except (RuntimeError, ValueError, TypeError, KeyError, ZeroDivisionError) as exc:
        return _failure(f"simulation error: {exc}", parsed=True)
    state = run.state
    n_hard = run.n_hard_violations + (1 if run.stopped_early else 0)
    gate = 0.3**n_hard
    targets = tg["wells"]
    setpoint = float(tg.get("setpoint_c", 25.0))
    scores = []
    all_ok = True
    for ref, target in targets.items():
        s, ok = evaluate_well(state, ref, target, setpoint)
        scores.append(s)
        all_ok = all_ok and ok
    r_goal = sum(scores) / len(scores) if scores else 0.0
    audited, dirty = contamination_audit(state, targets)
    r_contam = 1.0 - dirty / audited if audited else 1.0
    r_precision = precision_score(state, float(tg.get("oracle_eps_mean", 0.0)))
    r_resource = resource_score(run.tips_used, run.clock_s, int(tg["oracle_tips"]), float(tg["oracle_time_s"]))
    total = gate * r_goal * (0.6 + 0.4 * (r_contam + r_precision + r_resource) / 3.0)
    n_contam = len(run.contamination_events) + dirty
    return {
        "total": float(total),
        "strict_pass": bool(all_ok and n_hard == 0 and n_contam == 0),
        "parsed": True,
        "components": {
            "gate": gate,
            "r_goal": r_goal,
            "r_contam": r_contam,
            "r_precision": r_precision,
            "r_resource": r_resource,
        },
        "n_hard_violations": n_hard,
        "n_contam": n_contam,
        "error": None,
    }
