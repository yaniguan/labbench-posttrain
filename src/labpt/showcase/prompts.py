"""Shared system prompt, compact output schemas, and few-shot selection for all showcase skills.

Every arm (base few-shot, constrained decoding, SFT, GRPO) uses the same
system prompt and schema text so that differences come from the policy, not
the prompt. Few-shot examples are drawn only from ``train_sft`` items.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

SKILLS = ("protocol", "recovery", "design")
TRAIN_SFT_SPLITS = frozenset({"sft", "train_sft"})
FEW_SHOT_MODES = ("fixed", "retrieval")
PRIVATE_KEYS = frozenset(
    {"hidden", "oracle_output", "teacher_output", "sft_target", "gold", "gold_intent", "gold_output", "reference_output"}
)
# Machine-readable fields that are redundant with the prompt text for a given skill.
RENDER_EXCLUDE: Mapping[str, frozenset[str]] = {"design": frozenset({"model"})}

SYSTEM_PROMPT = (
    "You operate a single-channel liquid-handling robot in a teaching lab that uses only benign materials: water, "
    "NaCl, KCl, sucrose, glycerol, ethanol (at most 20% v/v), phosphate/acetate/citrate buffer salts, two food dyes, "
    "and three pH indicators. Each task gives you a deck, measurements, or an experiment history. Work out the "
    "chemistry and the liquid handling carefully (C1V1 = C2V2, Henderson-Hasselbalch, Beer-Lambert, pipette volume "
    "ranges) and answer with exactly one JSON object that follows the schema for the task. Use only the keys in the "
    "schema. Do not write any text before or after the JSON."
)

_PRIMITIVES = (
    '{"op": "pick_up_tip", "pipette"}, {"op": "aspirate", "pipette", "src", "vol"}, '
    '{"op": "dispense", "pipette", "dst", "vol"?}, {"op": "mix", "pipette", "well", "vol", "reps"}, '
    '{"op": "drop_tip", "pipette"}, {"op": "wait", "seconds"}, {"op": "set_temp", "celsius"}, '
    '{"op": "read_abs", "well", "wavelength_nm"}, {"op": "read_ph", "well"}'
)

SCHEMAS: Mapping[str, str] = {
    "protocol": (
        "Task: turn the goal into a liquid-handling protocol.\n"
        'Output: {"actions": [ACTION, ...]}\n'
        'ACTION is a transfer macro {"op": "transfer", "pipette": "left"|"right", "src": "slot:well", '
        '"dst": ["slot:well", ...], "vol": [uL, ...], "new_tip": "always"|"once"|"never", "mix_after"?: [reps, uL]}, '
        'a "distribute" macro with the same fields, or a primitive: ' + _PRIMITIVES + ". Volumes must lie within the "
        "chosen pipette range."
    ),
    "recovery": (
        "Task: diagnose the faults in the run trace and patch the run.\n"
        'Output: {"diagnosis": [{"fault": FAULT, "where": {"pipette"|"well"|"step"|"reservoir": VALUE}, '
        '"evidence_steps": [int, ...]}], "affected_wells": ["slot:well", ...], "recovery": [ACTION, ...]}\n'
        "FAULT is one of partial_clog, air_aspiration, underfilled_source, temp_drift, reader_saturation, "
        "tiprack_misreg, mislabeled_stock, edge_evaporation, pipette_cal_offset. The where key is pipette "
        '("left"|"right") for partial_clog and pipette_cal_offset, reservoir ("slot:well") for air_aspiration and '
        'underfilled_source, well ("slot:well") for mislabeled_stock, tiprack (slot) for tiprack_misreg, module for '
        "temp_drift, reader for reader_saturation, and plate (slot) for edge_evaporation.\n"
        "Recovery actions are protocol actions (" + _PRIMITIVES + ", transfer, distribute) plus "
        '{"op": "replace_tip", "pipette"}, {"op": "refill_reservoir", "well", "vol"}, {"op": "topup", "well", "vol"}, '
        '{"op": "dilute_and_reread", "well", "factor", "wavelength_nm"?}, {"op": "recalibrate", "pipette", "factor"}, '
        '{"op": "discard_well", "well"}, {"op": "skip_tips", "pipette", "n"?|"positions"?}, and '
        '{"op": "set_temp", "celsius"}.\n'
        "Input format: well_targets groups wells that share one target; well lists such as \"6:A10-C10,E10\" and "
        "tip-rack missing lists (A1-H4 = columns 1-4) are column-major ranges on that labware; a protocol read "
        "action with a wells list reads each well in order. The trace has one row per executed step: an op letter, "
        "then P (pick_up_tip) step pip pos tip dT; A (aspirate) step pip src vol tip pk pl lld dl dT; D (dispense) "
        "step pip dst vol tip grav dT; X (drop_tip) step pip dT; R (read_abs at abs_wavelength_nm) step well abs dT; "
        "H (read_ph) step well pH dT; S (level survey at survey_step) well lld dl; J {json} for other ops. "
        "pip L/R = left/right; tip 1/0 = tip detected; vol = requested uL (= on an aspirate: sum of the following "
        "dispenses); pk/pl = peak/plateau aspiration pressure, Pa; lld = liquid level, mm; dl = lld minus expected "
        "level, 0.01 mm; grav = dispensed mass, mg; dT = plate temperature minus temp_setpoint_c, 0.01 C; "
        "- = not measured; clock_end_s = run time at the failure point."
    ),
    "design": (
        "Task: choose the next batch of experiments.\n"
        'Output: {"analysis": {"est_params": {NAME: number}, "predicted_optimum": POINT, "predicted_value": number}, '
        '"next_batch": [POINT, ...], "rationale": "<= 60 words"}\n'
        "POINT maps every active factor name to a number on its resolution grid (or one of its choices) within "
        "[lo, hi]. next_batch has exactly budget.batch_size points, and each point must be preparable from the "
        "stocks with legal pipette volumes. est_params may only use the listed param_names. predicted_value is "
        "your honest estimate of the objective at predicted_optimum."
    ),
}


def item_skill(item: Mapping[str, Any]) -> str:
    skill = item.get("skill")
    if skill not in SKILLS:
        raise ValueError(f"item has unknown skill {skill!r}; expected one of {SKILLS}")
    return str(skill)


def public_input(item: Mapping[str, Any]) -> dict[str, Any]:
    """Policy-visible task input with private and redundant fields removed."""
    skill = item_skill(item)
    src = item["input"] if "input" in item else {k: v for k, v in item.items() if k not in {"id", "skill", "split", "seed"}}
    drop = PRIVATE_KEYS | RENDER_EXCLUDE.get(skill, frozenset())
    return {k: v for k, v in src.items() if k not in drop}


TASK_PREFIX = "Task input:\n"


def task_view(item: Mapping[str, Any]) -> Any:
    """The object the task turn shows: ``public_input``, or its compact view for recovery."""
    inp = public_input(item)
    if item_skill(item) == "recovery":
        from .skill2_recovery.compact import compact_input

        return compact_input(inp)
    return inp


def render_task(item: Mapping[str, Any]) -> str:
    """User-turn text for one item: compact JSON (recovery: JSON header plus a tabular trace)."""
    view = task_view(item)
    if item_skill(item) == "recovery":
        from .skill2_recovery.compact import render_compact

        return TASK_PREFIX + render_compact(view)
    return TASK_PREFIX + json.dumps(view, separators=(",", ":"), ensure_ascii=True)


def parse_task_text(skill: str, text: str) -> Any:
    """Inverse of ``render_task``: the task view shown in a user turn."""
    if not text.startswith(TASK_PREFIX):
        raise ValueError("user turn does not start with the task-input prefix")
    body = text[len(TASK_PREFIX):]
    if skill == "recovery":
        from .skill2_recovery.compact import parse_compact

        return parse_compact(body)
    return json.loads(body)


def reference_output(item: Mapping[str, Any]) -> Any:
    """Target output used for demonstrations: ``sft_target``, else oracle, else teacher output."""
    for key in ("sft_target", "oracle_output", "teacher_output"):
        if item.get(key) is not None:
            return item[key]
    raise ValueError(f"item {item.get('id')!r} has no reference output for a demonstration")


def format_prompt(item: Mapping[str, Any], few_shot_examples: Sequence[Mapping[str, Any]] | None = None) -> list[dict[str, str]]:
    """Chat messages: system prompt plus skill schema, optional demonstrations, then the task."""
    skill = item_skill(item)
    messages = [{"role": "system", "content": SYSTEM_PROMPT + "\n\n" + SCHEMAS[skill]}]
    for ex in few_shot_examples or ():
        if item_skill(ex) != skill:
            raise ValueError("few-shot examples must come from the same skill as the item")
        messages.append({"role": "user", "content": render_task(ex)})
        messages.append({"role": "assistant", "content": json.dumps(reference_output(ex), separators=(",", ":"))})
    messages.append({"role": "user", "content": render_task(item)})
    return messages


def prompt_hash(item: Mapping[str, Any]) -> str:
    """sha256 of the whitespace- and number-normalized task text."""
    text = re.sub(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", "#", render_task(item))
    text = re.sub(r"\s+", " ", text).strip()
    return hashlib.sha256(text.encode()).hexdigest()


def _stable_key(item: Mapping[str, Any]) -> str:
    ident = item.get("id")
    raw = str(ident) if ident is not None else render_task(item)
    return hashlib.sha256(raw.encode()).hexdigest()


_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")


_FEATURE_CACHE: dict[tuple[str, str], frozenset[str]] = {}
_POOL_HASH_CACHE: dict[tuple[str, str], str] = {}


def _pool_prompt_hash(item: Mapping[str, Any]) -> str:
    """``prompt_hash`` of a few-shot candidate, cached by (id, split): the pool is re-scanned for every query."""
    ident = item.get("id")
    if ident is None:
        return prompt_hash(item)
    key = (str(ident), str(item.get("split")))
    if key not in _POOL_HASH_CACHE:
        if len(_POOL_HASH_CACHE) > 50_000:
            _POOL_HASH_CACHE.clear()
        _POOL_HASH_CACHE[key] = prompt_hash(item)
    return _POOL_HASH_CACHE[key]


def _features(item: Mapping[str, Any]) -> frozenset[str]:
    ident = item.get("id")
    if ident is None:
        return _compute_features(item)
    key = (str(ident), str(item.get("split")))
    if key not in _FEATURE_CACHE:
        if len(_FEATURE_CACHE) > 50_000:
            _FEATURE_CACHE.clear()
        _FEATURE_CACHE[key] = _compute_features(item)
    return _FEATURE_CACHE[key]


def _compute_features(item: Mapping[str, Any]) -> frozenset[str]:
    inp = public_input(item)
    feats = {t.lower() for t in _TOKEN_RE.findall(json.dumps(inp))}
    if item_skill(item) == "design":
        factors = inp.get("factors", [])
        feats |= {f"landscape={inp.get('landscape')}", f"n_factors={len(factors)}"}
        feats |= {f"factor={f.get('name')}" for f in factors}
        feats.add(f"batch={inp.get('budget', {}).get('batch_size')}")
    return frozenset(feats)


def select_few_shot(
    train_sft_items: Sequence[Mapping[str, Any]],
    item: Mapping[str, Any],
    mode: str = "fixed",
    k: int = 3,
) -> list[dict[str, Any]]:
    """Pick ``k`` demonstrations for ``item`` from ``train_sft_items`` only.

    ``fixed`` returns the same ``k`` examples for every item of a skill (the
    lowest id hashes). ``retrieval`` ranks by Jaccard similarity of task
    features, ties broken by id hash. Any candidate labeled with a split other
    than ``train_sft`` raises ``ValueError``; the item itself and candidates
    with an identical prompt are never selected.
    """
    if mode not in FEW_SHOT_MODES:
        raise ValueError(f"mode must be one of {FEW_SHOT_MODES}, got {mode!r}")
    if k < 0:
        raise ValueError("k must be non-negative")
    for c in train_sft_items:
        split = c.get("split")
        if split is not None and split not in TRAIN_SFT_SPLITS:
            raise ValueError(f"few-shot candidate {c.get('id')!r} comes from split {split!r}, not train_sft")
    skill = item_skill(item)
    own_hash = prompt_hash(item)
    pool = [
        c
        for c in train_sft_items
        if item_skill(c) == skill
        and (item.get("id") is None or c.get("id") != item.get("id"))
        and _pool_prompt_hash(c) != own_hash
    ]
    if mode == "fixed":
        ranked = sorted(pool, key=_stable_key)
    else:
        target = _features(item)

        def score(c: Mapping[str, Any]) -> tuple[float, str]:
            f = _features(c)
            jac = len(f & target) / max(len(f | target), 1)
            return (-jac, _stable_key(c))

        ranked = sorted(pool, key=score)
    return [dict(c) for c in ranked[:k]]
