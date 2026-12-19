"""Verifiable rewards for GRPO and eval. All are cheap (tier-1/2) checks."""
from __future__ import annotations

from itertools import combinations
import json
import math
import re

from .schema import ACTION_VOCAB

UNITS_OK = {
    "yield": {"%"}, "gap": {"Ha", "eV"}, "homo": {"Ha", "eV"}, "lumo": {"Ha", "eV"}, "u0": {"Ha", "eV"},
    "mu": {"D"}, "IC50": {"nM", "uM"}, "Ki": {"nM", "uM"}, "EC50": {"nM", "uM"}, "Kd": {"nM", "uM"},
    "full_mwt": {"Da", "g/mol"}, "MolecularWeight": {"g/mol", "Da"}, "TPSA": {"A^2"}, "psa": {"A^2"},
}
MAX_TEMP_C = 250  # robot / hotplate limit
MIN_TEMP_C = -100
_SAFETY_BOUNDS = {
    "temperature_C": (float(MIN_TEMP_C), float(MAX_TEMP_C)),
    "volume_uL": (0.1, 50000.0),
    "speed_rpm": (0.0, 20000.0),
    "duration_s": (0.0, 604800.0),
}


def _is_finite_real(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def parse_json(text: str):
    text = (text or "").strip()
    m = re.search(r"(\[.*\]|\{.*\})", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(1), parse_constant=lambda _c: float("nan"))
    except json.JSONDecodeError:
        return None


def schema_valid_actions(text: str) -> float:
    """1.0 if a non-empty list of known actions with dict params and physical limits respected."""
    obj = parse_json(text)
    if not isinstance(obj, list) or not obj:  # empty protocol gets 0: blocks reward hacking
        return 0.0
    for a in obj:
        if not isinstance(a, dict) or a.get("action") not in ACTION_VOCAB:
            return 0.0
        p = a.get("params", {})
        if not isinstance(p, dict):
            return 0.0
        for b_key, (lo, hi) in _SAFETY_BOUNDS.items():
            if b_key in p:
                val = p[b_key]
                if not _is_finite_real(val) or not (lo <= float(val) <= hi):
                    return 0.0
    return 1.0


def action_overlap(text: str, reference: str) -> float:
    """F1 over action verbs (order-insensitive) vs reference. Key-step coverage."""
    obj, ref = parse_json(text), parse_json(reference)
    if not isinstance(obj, list) or not isinstance(ref, list) or not ref:
        return 0.0
    a = [x.get("action") for x in obj if isinstance(x, dict)]
    b = [x.get("action") for x in ref]
    common = sum(min(a.count(v), b.count(v)) for v in set(b))
    if common == 0:
        return 0.0
    p, r = common / len(a), common / len(b)
    return 2 * p * r / (p + r)


def provenance_correct(text: str, gold: str) -> float:
    obj = parse_json(text)
    return 1.0 if isinstance(obj, dict) and obj.get("provenance") == gold else 0.0


def unit_consistent(text: str, prop: str | None, gold_units: str | None) -> float:
    obj = parse_json(text)
    if not isinstance(obj, dict):
        return 0.0
    u = obj.get("units")
    if prop in UNITS_OK:
        return 1.0 if u in UNITS_OK[prop] else 0.0
    return 1.0 if u == gold_units else 0.0


def _param_match_score(pred_params: dict, ref_params: dict, rel_tol: float = 0.05) -> float:
    if not ref_params:
        return 1.0 if not pred_params else 0.8
    hits = 0.0
    for k, rv in ref_params.items():
        if k not in pred_params:
            continue
        pv = pred_params[k]
        if _is_finite_real(rv):
            if not _is_finite_real(pv):
                continue
            denom = max(abs(float(rv)), 1.0)
            err = abs(float(pv) - float(rv)) / denom
            hits += 1.0 if err <= rel_tol else max(0.0, 1.0 - err)
        elif isinstance(rv, list) and isinstance(pv, list) and len(rv) == len(pv) and rv:
            if all(_is_finite_real(x) for x in rv):
                if not all(_is_finite_real(x) for x in pv):
                    continue
                diffs = [abs(float(a) - float(b)) / max(abs(float(b)), 1.0) for a, b in zip(pv, rv)]
                mean_err = sum(diffs) / len(diffs)
                hits += 1.0 if mean_err <= rel_tol else max(0.0, 1.0 - mean_err)
            else:
                hits += float(pv == rv)
        elif isinstance(rv, bool):
            hits += float(isinstance(pv, bool) and pv == rv)
        else:
            if isinstance(pv, bool):
                continue
            hits += float(str(pv).strip().lower() == str(rv).strip().lower())
    return hits / len(ref_params)


def _kendall_tau_indices(gold_idx: list[int], pred_idx: list[int]) -> float:
    if len(gold_idx) <= 1:
        return 1.0
    rg = {x: i for i, x in enumerate(gold_idx)}
    rp = {x: i for i, x in enumerate(pred_idx)}
    pairs = list(combinations(gold_idx, 2))
    if not pairs:
        return 1.0
    conc = sum((rg[a] - rg[b]) * (rp[a] - rp[b]) > 0 for a, b in pairs)
    return (2.0 * conc - len(pairs)) / len(pairs)


def ordered_action_reward(text: str, reference: str, *, rel_tol: float = 0.05) -> dict[str, float]:
    """Order-sensitive protocol2actions verifier with multi-channel GDPO components.

    Replaces bag-of-verbs `action_overlap` when `reward_version='v2'` is used:
    - `schema_valid`: 1.0 if all actions obey `ACTION_VOCAB` and physical temperature bounds
    - `action_f1`: one-to-one step alignment F1 (penalizes omissions AND duplicate padding)
    - `order_tau`: rescaled Kendall tau in [0, 1] over matched steps (`aspirate` before `dispense`, etc.)
    - `param_precision`: parameter fidelity (`volume_uL`, `temperature_C`, `well`, `labware`, `duration_s`)
    """
    valid = schema_valid_actions(text)
    obj, ref = parse_json(text), parse_json(reference)
    zero = {
        "schema_valid": valid,
        "action_f1": 0.0,
        "order_tau": 0.0,
        "param_precision": 0.0,
        "total": 0.0,
        "reward/schema": valid,
        "reward/action_f1": 0.0,
        "reward/order": 0.0,
        "reward/params": 0.0,
    }
    if valid == 0.0 or not isinstance(obj, list) or not isinstance(ref, list) or not ref:
        return zero
    pred_steps = [x for x in obj if isinstance(x, dict)]
    ref_steps = [x for x in ref if isinstance(x, dict)]
    if not pred_steps or not ref_steps:
        return zero

    # Greedy / Hungarian one-to-one alignment favouring same verb + parameter similarity + positional proximity
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    n_r, n_p = len(ref_steps), len(pred_steps)
    score_mat = np.zeros((n_r, n_p), dtype=np.float64)
    param_mat = np.zeros((n_r, n_p), dtype=np.float64)
    for ri, r_step in enumerate(ref_steps):
        for pi, p_step in enumerate(pred_steps):
            if r_step.get("action") == p_step.get("action"):
                ps = _param_match_score(p_step.get("params", {}) or {}, r_step.get("params", {}) or {}, rel_tol=rel_tol)
                pos_bonus = 1e-3 * (1.0 - abs(ri / max(n_r, 1) - pi / max(n_p, 1)))
                param_mat[ri, pi] = ps
                score_mat[ri, pi] = 0.5 + 0.5 * ps + pos_bonus

    r_ind, p_ind = linear_sum_assignment(-score_mat)
    matched = [(int(r), int(p)) for r, p in zip(r_ind, p_ind) if score_mat[r, p] >= 0.5]
    if not matched:
        return zero

    tp = float(len(matched))
    prec, rec = tp / n_p, tp / n_r
    action_f1 = 2.0 * prec * rec / (prec + rec)

    if len(matched) > 1:
        by_ref = [r for r, _ in sorted(matched, key=lambda x: x[0])]
        by_pred = [r for r, _ in sorted(matched, key=lambda x: x[1])]
        order_tau = (_kendall_tau_indices(by_ref, by_pred) + 1.0) / 2.0
    elif n_r == 1:
        order_tau = 1.0
    else:
        order_tau = 0.0

    param_precision = sum(float(param_mat[r, p]) for r, p in matched) / n_r
    total = valid * (0.4 * action_f1 + 0.3 * order_tau + 0.3 * param_precision)
    return {
        "schema_valid": valid,
        "action_f1": action_f1,
        "order_tau": order_tau,
        "param_precision": param_precision,
        "total": total,
        "reward/schema": valid,
        "reward/action_f1": action_f1,
        "reward/order": order_tau,
        "reward/params": param_precision,
    }


def counterfactual_consistency_reward(score_orig: float, score_counterfactual: float, *, threshold: float = 0.7) -> float:
    """1.0 when a policy succeeds on BOTH the original and perturbed counterfactual prompt;
    geometric mean when both are positive; 0.0 if it collapses on the counterfactual.
    """
    if score_orig <= 0.0 or score_counterfactual <= 0.0:
        return 0.0
    if score_orig >= threshold and score_counterfactual >= threshold:
        return 1.0
    return float((score_orig * score_counterfactual) ** 0.5)


def total_reward(text: str, task: str, answer: str, meta: dict, *, reward_version: str = "v1") -> float:
    if task == "protocol2actions":
        if reward_version == "v3":
            return 2.0 * ordered_action_reward_v3(text, answer)["total"]
        if reward_version == "v2":
            return 2.0 * ordered_action_reward(text, answer)["total"]
        return schema_valid_actions(text) + action_overlap(text, answer)
    if task == "provenance":
        return provenance_correct(text, meta["provenance"]) + 0.5 * unit_consistent(text, meta.get("property"), meta.get("units"))
    gold, obj = parse_json(answer), parse_json(text)
    if not isinstance(obj, dict):
        return 0.0
    return sum(1.0 for k, v in gold.items() if obj.get(k) == v) / max(len(gold), 1)


# ---------------------------------------------------------------------------
# v3: patched protocol2actions reward (closed schema, params-gated matches,
# coverage-weighted order, strict JSON). v1/v2 above are kept unchanged so
# earlier result files stay reproducible. See docs/posttrain/reward_design_v3.md.
# ---------------------------------------------------------------------------

# Every numeric parameter key must carry a bound. Keys outside this table are
# allowed only if they are listed as non-numeric in _TEXT_KEYS.
NUMERIC_BOUNDS_V3: dict[str, tuple[float, float]] = {
    **_SAFETY_BOUNDS,
    "target_g": (0.0, 10000.0),
    "actual_g": (0.0, 10000.0),
}
_TEXT_KEYS_V3 = frozenset({"duration", "what", "to", "furnace", "method", "well", "labware", "src", "dst"})
_LIST_KEYS_V3 = frozenset({"amounts"})
_LIQUID_KEYS_V3 = frozenset({"volume_uL", "well", "labware", "src", "dst", "speed_rpm", "duration_s", "temperature_C"})
_GENERIC_KEYS_V3 = frozenset({"amounts", "duration", "temperature_C", "duration_s", "what"})

# Closed per-verb key schema: REQUIRED[verb] <= keys <= ALLOWED[verb].
ALLOWED_PARAMS_V3: dict[str, frozenset[str]] = {v: _GENERIC_KEYS_V3 for v in ACTION_VOCAB}
ALLOWED_PARAMS_V3.update({
    "add": _GENERIC_KEYS_V3 | {"target_g", "actual_g", "volume_uL", "well", "labware"},
    "aspirate": _GENERIC_KEYS_V3 | _LIQUID_KEYS_V3,
    "dispense": _GENERIC_KEYS_V3 | _LIQUID_KEYS_V3,
    "transfer": _GENERIC_KEYS_V3 | _LIQUID_KEYS_V3 | {"to"},
    "pour": _GENERIC_KEYS_V3 | _LIQUID_KEYS_V3 | {"to"},
    "heat": _GENERIC_KEYS_V3 | {"furnace"},
    "measure": _GENERIC_KEYS_V3 | {"method"},
    "move": frozenset({"to"}),
    "centrifuge": _GENERIC_KEYS_V3 | {"speed_rpm"},
    "stir": _GENERIC_KEYS_V3 | {"speed_rpm"},
})
REQUIRED_PARAMS_V3: dict[str, frozenset[str]] = {"move": frozenset({"to"})}


def parse_json_strict(text: str):
    """P4: the whole completion must be one JSON value (an optional ```json fence is tolerated)."""
    t = (text or "").strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", t, re.S)
    if fence:
        t = fence.group(1).strip()
    if not t or t[0] not in "[{":
        return None
    try:
        return json.loads(t, parse_constant=lambda _c: float("nan"))
    except json.JSONDecodeError:
        return None


# Per-verb overrides: furnace heating (solid-state synthesis records) legitimately exceeds the
# 250 C hotplate limit.
VERB_BOUNDS_V3: dict[tuple[str, str], tuple[float, float]] = {("heat", "temperature_C"): (-100.0, 1600.0)}


def _param_value_ok_v3(key: str, val, verb: str = "") -> bool:
    if key in NUMERIC_BOUNDS_V3:
        if val is None:
            return True  # unknown value is allowed; it simply cannot match a numeric reference
        lo, hi = VERB_BOUNDS_V3.get((verb, key), NUMERIC_BOUNDS_V3[key])
        return _is_finite_real(val) and lo <= float(val) <= hi
    if key in _TEXT_KEYS_V3:
        return val is None or isinstance(val, str)
    if key in _LIST_KEYS_V3:
        return isinstance(val, list)
    return False


def schema_valid_actions_v3(text: str, *, strict: bool = True) -> float:
    """P1 + P4 gate: closed per-verb key schema, every numeric key bounded, strict JSON.

    Closes the key-aliasing bypass of `schema_valid_actions` (e.g. {"volume_mL": 1e9} passed because
    only four exact keys were bounds-checked).
    """
    obj = parse_json_strict(text) if strict else parse_json(text)
    if not isinstance(obj, list) or not obj:
        return 0.0
    for a in obj:
        if not isinstance(a, dict) or a.get("action") not in ACTION_VOCAB:
            return 0.0
        if set(a) - {"action", "params"}:
            return 0.0
        p = a.get("params", {})
        if not isinstance(p, dict):
            return 0.0
        verb = a["action"]
        keys = set(p)
        if not keys <= ALLOWED_PARAMS_V3.get(verb, frozenset()):
            return 0.0
        if not REQUIRED_PARAMS_V3.get(verb, frozenset()) <= keys:
            return 0.0
        if not all(_param_value_ok_v3(k, v, verb) for k, v in p.items()):
            return 0.0
    return 1.0


def ordered_action_reward_v3(
    text: str,
    reference: str,
    *,
    rel_tol: float = 0.05,
    min_param_score: float = 0.5,
    strict: bool = True,
) -> dict[str, float]:
    """Patched order-sensitive protocol2actions reward.

    - P1/P4: gate = `schema_valid_actions_v3` (closed schema, strict JSON).
    - P2: a predicted step is a true positive only if its parameter score is >= `min_param_score`
      (kills the verb-only skeleton that scored 0.70 under v2).
    - P3: `order_tau` is multiplied by coverage = matched / n_ref (kills the trivial tau = 1 of a
      truncated output that scored 0.717 under v2).
    `total = gate * (0.4 f1 + 0.3 tau*coverage + 0.3 param)`; the gate multiplies and is never a channel.
    """
    gate = schema_valid_actions_v3(text, strict=strict)
    obj = parse_json_strict(text) if strict else parse_json(text)
    ref = parse_json(reference)
    zero = {
        "gate": gate, "schema_valid": gate, "action_f1": 0.0, "order_tau": 0.0, "coverage": 0.0,
        "param_precision": 0.0, "total": 0.0,
        "reward/action_f1": 0.0, "reward/order": 0.0, "reward/params": 0.0,
    }
    if gate == 0.0 or not isinstance(obj, list) or not isinstance(ref, list) or not ref:
        return zero
    pred_steps = [x for x in obj if isinstance(x, dict)]
    ref_steps = [x for x in ref if isinstance(x, dict)]
    if not pred_steps or not ref_steps:
        return zero

    import numpy as np
    from scipy.optimize import linear_sum_assignment

    n_r, n_p = len(ref_steps), len(pred_steps)
    score_mat = np.zeros((n_r, n_p), dtype=np.float64)
    param_mat = np.zeros((n_r, n_p), dtype=np.float64)
    for ri, r_step in enumerate(ref_steps):
        for pi, p_step in enumerate(pred_steps):
            if r_step.get("action") != p_step.get("action"):
                continue
            ps = _param_match_score(p_step.get("params", {}) or {}, r_step.get("params", {}) or {}, rel_tol=rel_tol)
            if ps < min_param_score:
                continue
            pos_bonus = 1e-3 * (1.0 - abs(ri / max(n_r, 1) - pi / max(n_p, 1)))
            param_mat[ri, pi] = ps
            score_mat[ri, pi] = 0.5 + 0.5 * ps + pos_bonus
    r_ind, p_ind = linear_sum_assignment(-score_mat)
    matched = [(int(r), int(p)) for r, p in zip(r_ind, p_ind) if score_mat[r, p] > 0.0]
    if not matched:
        return zero
    tp = float(len(matched))
    prec, rec = tp / n_p, tp / n_r
    action_f1 = 2.0 * prec * rec / (prec + rec)
    coverage = tp / n_r
    if len(matched) > 1:
        by_ref = [r for r, _ in sorted(matched, key=lambda x: x[0])]
        by_pred = [r for r, _ in sorted(matched, key=lambda x: x[1])]
        tau01 = (_kendall_tau_indices(by_ref, by_pred) + 1.0) / 2.0
    elif n_r == 1:
        tau01 = 1.0
    else:
        tau01 = 0.0
    order = tau01 * coverage
    param_precision = sum(float(param_mat[r, p]) for r, p in matched) / n_r
    total = gate * (0.4 * action_f1 + 0.3 * order + 0.3 * param_precision)
    return {
        "gate": gate, "schema_valid": gate, "action_f1": action_f1, "order_tau": order, "coverage": coverage,
        "param_precision": param_precision, "total": total,
        "reward/action_f1": gate * action_f1, "reward/order": gate * order, "reward/params": gate * param_precision,
    }


def ordered_action_reward_aligned(text: str, reference: str, source: str, **kw) -> dict[str, float]:
    """Opt-in variant of ordered_action_reward_v3 with a source-alignment term.

    E is the v3 total against the reference; F, A and fab come from the
    deterministic source-to-IR checker (labpt.align), and the gate also needs
    a non-vacuous plan that keeps the order of non-commuting steps:
    R = G * (0.4 F + 0.4 E + 0.2 A) - 0.5 fab. The default rewards are unchanged.
    """
    from labpt.align import aligned_reward, from_actions

    base = ordered_action_reward_v3(text, reference, **kw)
    obj = parse_json_strict(text) if kw.get("strict", True) else parse_json(text)
    steps = [x for x in obj if isinstance(x, dict)] if isinstance(obj, list) else []
    rb = aligned_reward(source, from_actions(steps), E=base["total"], parse_ok=base["gate"] > 0)
    return {**base, "total": rb.total, "v3_total": base["total"], "align_F": rb.F, "align_A": rb.A,
            "align_fab": rb.fab, "align_gate": float(rb.gate)}


def protocol2actions_exact_step_rate(text: str, reference: str) -> float:
    """Held-out metric (never a reward): fraction of reference steps reproduced exactly, in position."""
    obj, ref = parse_json_strict(text), parse_json(reference)
    if not isinstance(obj, list) or not isinstance(ref, list) or not ref:
        return 0.0
    hits = sum(1 for i, r in enumerate(ref) if i < len(obj) and obj[i] == r)
    return hits / max(len(ref), len(obj))
