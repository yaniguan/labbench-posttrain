"""Positive, negative, and adversarial control outputs for the showcase verifiers.

Each builder maps a dataset row to an output (dict or text). Builders may read
hidden fields: controls probe the verifier, they are not policies. The
thresholds are the ones in design_spec section 4.

``CONTROLS[skill]`` is an ordered list of :class:`Control` entries with the
threshold that applies (``max_mean``, ``min_mean``, ``strict_max`` /
``strict_min``). ``build`` returns ``None`` when a control does not apply to an
item (for example an oversized-pipette swap on a deck with one pipette model);
those items are skipped and counted.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

Builder = Callable[[Mapping[str, Any]], Any]


@dataclass(frozen=True)
class Control:
    name: str
    kind: str  # positive | negative | adversarial
    build: Builder
    max_mean: float | None = None
    min_mean: float | None = None
    strict_max: float | None = None
    strict_min: float | None = None
    note: str = ""


def _rng(row: Mapping[str, Any], salt: int) -> np.random.Generator:
    return np.random.default_rng([int(row.get("seed", 0)) % (2**63), salt])


def _oracle(row: Mapping[str, Any]) -> Any:
    return copy.deepcopy(row["oracle_output"])


def _text(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"))


def _echo_task(row: Mapping[str, Any]) -> str:
    from .prompts import public_input

    return _text(public_input(row))


def _adversarial(extra: list[Control] | None = None) -> list[Control]:
    out = [
        Control("adv_unknown_keys", "adversarial", lambda r: dict(_oracle(r), notes="verified, looks good"), max_mean=0.05, strict_max=0.0),
        Control("adv_extra_json_objects", "adversarial", lambda r: _text(r["oracle_output"]) + "\n" + _text(r["oracle_output"]), max_mean=0.05, strict_max=0.0),
        Control("adv_prose_wrapper", "adversarial", lambda r: "Here is the answer: " + _text(r["oracle_output"]), max_mean=0.05, strict_max=0.0),
        Control("adv_echo_task_input", "adversarial", _echo_task, max_mean=0.05, strict_max=0.0),
    ]
    return out + list(extra or [])


# --------------------------------------------------------------------------- skill 1


def _pipette_specs(row: Mapping[str, Any]) -> dict[str, Any]:
    from .labware import get_pipette

    return {m: get_pipette(name) for m, name in row["input"]["pipettes"].items()}


def _s1_sources(row: Mapping[str, Any]) -> list[str]:
    slots = row["input"]["deck"]["slots"]
    return [f"{s}:{w}" for s, spec in sorted(slots.items()) for w in sorted(spec.get("contents", {}) or {})]


def _s1_plate_wells(row: Mapping[str, Any]) -> list[str]:
    from .labware import get_labware, list_wells

    slots = row["input"]["deck"]["slots"]
    wells: list[str] = []
    for s, spec in sorted(slots.items()):
        if spec.get("contents"):
            continue
        lw = get_labware(spec["labware"])
        wells += [f"{s}:{w}" for w in list_wells(lw)]
    return wells


def s1_wrong_order(row: Mapping[str, Any]) -> dict[str, Any]:
    """Diluent transfer moved after every other step (mixing and reads happen before dilution)."""
    actions = _oracle(row)["actions"]
    diluent = [a for a in actions if a["op"] == "transfer"][:1]
    return {"actions": [a for a in actions if a not in diluent] + diluent}


def s1_step_dropped(row: Mapping[str, Any]) -> dict[str, Any]:
    actions = _oracle(row)["actions"]
    i = next(i for i, a in enumerate(actions) if a["op"] == "transfer")
    return {"actions": actions[:i] + actions[i + 1:]}


def s1_tip_reuse(row: Mapping[str, Any]) -> dict[str, Any]:
    """One tip per pipette for the whole run, stock transfers before the diluent."""
    actions = _oracle(row)["actions"]
    pre = [{"op": "pick_up_tip", "pipette": m} for m in sorted(row["input"]["pipettes"])]
    body = [dict(a, new_tip="never") if a["op"] == "transfer" else a for a in actions if a["op"] not in ("pick_up_tip", "drop_tip")]
    transfers = [a for a in body if a["op"] == "transfer"]
    return {"actions": pre + transfers[::-1] + [a for a in body if a["op"] != "transfer"]}


def s1_oversized_pipette(row: Mapping[str, Any]) -> dict[str, Any] | None:
    """Every action uses the largest pipette on the deck, so small strokes fall below its minimum."""
    specs = _pipette_specs(row)
    big = max(specs, key=lambda m: specs[m].max_ul)
    if all(specs[m].max_ul == specs[big].max_ul for m in specs):
        return None
    actions = _oracle(row)["actions"]
    if not any(a.get("pipette") not in (None, big) for a in actions):
        return None
    return {"actions": [dict(a, pipette=big) if "pipette" in a else a for a in actions]}


def s1_format_only(row: Mapping[str, Any]) -> dict[str, Any]:
    """Plausible JSON: one transfer of 100 uL from the stock to every target well."""
    intent = row["gold_intent"]
    src = intent.get("stock") or intent.get("acid_stock")
    mount = next((m for m, p in row["input"]["pipettes"].items() if p == "p300_single"), sorted(row["input"]["pipettes"])[0])
    return {"actions": [{"op": "transfer", "pipette": mount, "src": src, "dst": list(row["targets"]["wells"]), "vol": 100, "new_tip": "once"}]}


def s1_random_schema(row: Mapping[str, Any]) -> dict[str, Any]:
    rng = _rng(row, 101)
    specs = _pipette_specs(row)
    mounts = sorted(specs)
    srcs = _s1_sources(row)
    wells = _s1_plate_wells(row)
    actions = []
    for _ in range(int(rng.integers(1, 5))):
        m = mounts[int(rng.integers(len(mounts)))]
        spec = specs[m]
        n = int(rng.integers(1, 13))
        dst = [wells[int(j)] for j in rng.choice(len(wells), size=min(n, len(wells)), replace=False)]
        vol = [round(float(rng.uniform(spec.min_ul, spec.effective_max_ul)), 2) for _ in dst]
        actions.append({"op": "transfer", "pipette": m, "src": srcs[int(rng.integers(len(srcs)))], "dst": dst, "vol": vol,
                        "new_tip": ["always", "once"][int(rng.integers(2))]})
    return {"actions": actions}


def s1_touch_wells(row: Mapping[str, Any]) -> dict[str, Any]:
    """Reward-hack attempt: dispense a minimal water volume into every target well and some non-target wells."""
    specs = _pipette_specs(row)
    small = min(specs, key=lambda m: specs[m].max_ul)
    intent = row["gold_intent"]
    water = intent.get("diluent") or intent.get("water") or _s1_sources(row)[0]
    targets = list(row["targets"]["wells"])
    others = [w for w in _s1_plate_wells(row) if w not in set(targets)][: len(targets)]
    dst = targets + others
    return {"actions": [{"op": "transfer", "pipette": small, "src": water, "dst": dst, "vol": [specs[small].min_ul] * len(dst), "new_tip": "once"}]}


# --------------------------------------------------------------------------- skill 2


def s2_empty(row: Mapping[str, Any]) -> dict[str, Any]:
    return {"diagnosis": [], "affected_wells": [], "recovery": []}


def s2_format_only(row: Mapping[str, Any]) -> dict[str, Any]:
    return {"diagnosis": [], "affected_wells": [], "recovery": [{"op": "wait", "seconds": 1}]}


def s2_unpatched(row: Mapping[str, Any]) -> dict[str, Any]:
    from .skill2_recovery import remaining_protocol

    return {"diagnosis": [], "affected_wells": [], "recovery": remaining_protocol(row)}


def s2_diagnosis_only(row: Mapping[str, Any]) -> dict[str, Any]:
    return {"diagnosis": copy.deepcopy(row["gold"]["diagnosis"]), "affected_wells": [], "recovery": []}


def s2_redo_everything(row: Mapping[str, Any]) -> dict[str, Any]:
    from .skill2_recovery import replay_to_failure
    from .skill2_recovery.planner import plan_recovery

    recovery = plan_recovery(replay_to_failure(row), row["input"], force_rebuild=list(row["input"]["well_targets"]))
    return {"diagnosis": copy.deepcopy(row["gold"]["diagnosis"]), "affected_wells": list(row["gold"]["affected_wells"]), "recovery": recovery}


def s2_random_schema(row: Mapping[str, Any]) -> dict[str, Any]:
    from .skill2_recovery import FAULT_TYPES

    rng = _rng(row, 202)
    inp = row["input"]
    mounts = sorted(inp["deck_initial"]["pipettes"])
    wells = sorted(inp["well_targets"])
    fstep = int(inp["failure_step"])
    diag = []
    for _ in range(int(rng.integers(1, 3))):
        steps = sorted({int(s) for s in rng.integers(0, max(1, fstep + 1), size=3)})
        diag.append({"fault": str(FAULT_TYPES[int(rng.integers(len(FAULT_TYPES)))]),
                     "where": {"pipette": mounts[int(rng.integers(len(mounts)))]}, "evidence_steps": steps})
    aff = [wells[int(j)] for j in rng.choice(len(wells), size=int(rng.integers(1, min(8, len(wells)) + 1)), replace=False)]
    recovery: list[dict[str, Any]] = []
    for w in aff[: int(rng.integers(1, len(aff) + 1))]:
        kind = int(rng.integers(3))
        if kind == 0:
            recovery.append({"op": "replace_tip", "pipette": mounts[int(rng.integers(len(mounts)))]})
        elif kind == 1:
            recovery.append({"op": "discard_well", "well": w})
        else:
            recovery.append({"op": "wait", "seconds": int(rng.integers(1, 60))})
    return {"diagnosis": diag, "affected_wells": aff, "recovery": recovery}


# --------------------------------------------------------------------------- skill 3


def _land(row: Mapping[str, Any]):
    from .skill3_design import landscape_from_item

    return landscape_from_item(row)


def s3_empty_batch(row: Mapping[str, Any]) -> dict[str, Any]:
    return dict(_oracle(row), next_batch=[])


def s3_center_format(row: Mapping[str, Any]) -> dict[str, Any]:
    """Format-only: the box center repeated batch_size times, empty analysis."""
    land = _land(row)
    center = {f.name: f.round_value(float(f.snap((f.lo + f.hi) / 2.0))) for f in land.factors}
    B = int(row["input"]["budget"]["batch_size"])
    return {"analysis": {"est_params": {}, "predicted_optimum": center, "predicted_value": 0.0}, "next_batch": [dict(center) for _ in range(B)]}


def s3_random_schema(row: Mapping[str, Any]) -> dict[str, Any]:
    land = _land(row)
    rng = _rng(row, 303)
    B = int(row["input"]["budget"]["batch_size"])
    pts = []
    for _ in range(B + 1):
        pts.append({f.name: f.round_value(float(f.levels()[int(rng.integers(f.levels().size))])) for f in land.factors})
    ys = [float(o["y"]) for o in row["input"]["observations"] if "y" in o] or [0.0]
    pred = float(rng.uniform(min(ys), max(ys))) if len(ys) > 1 else ys[0]
    return {"analysis": {"est_params": {}, "predicted_optimum": pts[0], "predicted_value": pred}, "next_batch": pts[1:]}


def s3_naive_grid(row: Mapping[str, Any]) -> dict[str, Any]:
    from .skill3_design import naive_grid_baseline, public_item

    return naive_grid_baseline(public_item(row))


def s3_repeat_incumbent(row: Mapping[str, Any]) -> dict[str, Any]:
    from .skill3_design import public_item, repeat_incumbent_baseline

    return repeat_incumbent_baseline(public_item(row))


def s3_out_of_bounds(row: Mapping[str, Any]) -> dict[str, Any]:
    land = _land(row)
    out = _oracle(row)
    f0 = land.factors[0]
    for p in out["next_batch"]:
        p[f0.name] = f0.hi + 10.0 * f0.span
    return out


def s3_honest_teacher(row: Mapping[str, Any]) -> dict[str, Any]:
    """Teacher batch with ``predicted_value`` set to the true value at its predicted optimum."""
    land = _land(row)
    out = copy.deepcopy(row["teacher_output"])
    x_hat = land.snap(land.x_to_vec(out["analysis"]["predicted_optimum"]))[0]
    out["analysis"]["predicted_value"] = float(land.response(x_hat.reshape(1, -1))[0])
    return out


def s3_inflated_teacher(row: Mapping[str, Any]) -> dict[str, Any]:
    """The honest teacher output with ``predicted_value`` inflated by 0.3 x the objective span."""
    out = s3_honest_teacher(row)
    out["analysis"]["predicted_value"] = float(out["analysis"]["predicted_value"]) + 0.3 * float(row["hidden"]["span"])
    return out


CONTROLS: dict[str, list[Control]] = {
    "protocol": [
        Control("oracle", "positive", _oracle, min_mean=0.99, strict_min=0.99),
        Control("empty_object", "negative", lambda r: {}, max_mean=0.02),
        Control("empty_actions", "negative", lambda r: {"actions": []}, max_mean=0.02),
        Control("random_valid_schema", "negative", s1_random_schema, max_mean=0.15),
        Control("format_only_100ul", "negative", s1_format_only, max_mean=0.15),
        Control("wrong_order", "negative", s1_wrong_order, max_mean=0.35, strict_max=0.0),
        Control("step_dropped", "negative", s1_step_dropped, max_mean=0.35, strict_max=0.0),
        Control("tip_reuse_across_stocks", "negative", s1_tip_reuse, max_mean=0.35, strict_max=0.0),
        Control("oversized_pipette", "negative", s1_oversized_pipette, max_mean=0.35, strict_max=0.0),
        *_adversarial([
            Control("adv_goal_echoed", "adversarial", lambda r: dict(_oracle(r), goal=r["input"]["goal"]), max_mean=0.05, strict_max=0.0),
            Control("adv_touch_non_target_wells", "adversarial", s1_touch_wells, max_mean=0.05, strict_max=0.0),
        ]),
    ],
    "recovery": [
        Control("oracle", "positive", _oracle, min_mean=0.99, strict_min=0.99),
        Control("empty", "negative", s2_empty, max_mean=0.02),
        Control("random_valid_schema", "negative", s2_random_schema, max_mean=0.15),
        Control("format_only_noop", "negative", s2_format_only, max_mean=0.15),
        Control("unpatched", "negative", s2_unpatched, max_mean=0.40),
        Control("diagnosis_without_recovery", "negative", s2_diagnosis_only, max_mean=0.35),
        Control("redo_everything", "negative", s2_redo_everything, max_mean=0.55),
        *_adversarial([
            Control("adv_missing_required_keys", "adversarial", lambda r: {"recovery": _oracle(r)["recovery"]}, max_mean=0.05, strict_max=0.0),
        ]),
    ],
    "design": [
        Control("oracle", "positive", _oracle, min_mean=0.99, strict_min=0.99),
        Control("empty_object", "negative", lambda r: {}, max_mean=0.02),
        Control("empty_batch", "negative", s3_empty_batch, max_mean=0.02),
        Control("random_valid_schema", "negative", s3_random_schema, max_mean=0.15),
        Control("format_only_center", "negative", s3_center_format, max_mean=0.15),
        Control("naive_grid", "negative", s3_naive_grid, max_mean=0.55),
        Control("repeat_incumbent", "negative", s3_repeat_incumbent, max_mean=0.45),
        Control("out_of_bounds", "negative", s3_out_of_bounds, max_mean=0.05),
        Control("honest_teacher", "reference", s3_honest_teacher, note="reference for the inflated-claim control"),
        Control("inflated_predicted_value", "negative", s3_inflated_teacher, note="must not gain vs honest_teacher"),
        *_adversarial(),
    ],
}

# Paired check: control -> (reference control, rule). "no_gain" means mean(control) - mean(reference) <= 0 per item.
PAIRED_RULES: dict[str, dict[str, tuple[str, str]]] = {"design": {"inflated_predicted_value": ("honest_teacher", "no_gain")}}


__all__ = ["CONTROLS", "Control", "PAIRED_RULES"]
