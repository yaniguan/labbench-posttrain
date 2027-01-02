"""Tests for Skill 2 (run diagnosis and recovery)."""

from __future__ import annotations

import json
import statistics
from functools import lru_cache

import pytest

from labpt.showcase.skill2_recovery import (
    FAULT_TYPES,
    generate_skill2_item,
    heuristic_solve,
    remaining_protocol,
    replay_to_failure,
    teacher_solve,
    verify_skill2,
)
from labpt.showcase.skill2_recovery.faults import ALARM_FAULTS, HELD_OUT_PAIRS, contains_held_out_pair
from labpt.showcase.skill2_recovery.planner import plan_recovery

N_PER_SPLIT = 40
HIDDEN_TRACE_FIELDS = {"vol_actual", "residual_ul", "action_index"}


@lru_cache(maxsize=None)
def _items(split: str, n: int = N_PER_SPLIT) -> tuple[dict, ...]:
    return tuple(generate_skill2_item(s, split) for s in range(n))


def _all_items() -> list[dict]:
    return list(_items("dev")) + list(_items("test_ood"))


# --------------------------------------------------------------------------- generator and oracle


def test_item_schema_and_no_leakage_in_trace():
    it = _items("dev")[0]
    assert it["skill"] == "recovery"
    assert set(it["input"]) >= {"protocol", "deck_initial", "operator_note", "trace", "well_targets", "failure_step", "recovery_limits"}
    assert set(it["oracle_output"]) == {"diagnosis", "affected_wells", "recovery"}
    for item in _items("dev"):
        assert item["input"]["trace"][-1]["op"] == "survey"
        for rec in item["input"]["trace"]:
            assert not HIDDEN_TRACE_FIELDS & set(rec)
        assert "hidden" not in item["input"]


def test_oracle_recovery_scores_and_strict_passes():
    items = _all_items()
    assert len(items) >= 30
    results = [verify_skill2(it, it["oracle_output"]) for it in items]
    assert statistics.mean(r["total"] for r in results) >= 0.99
    assert all(r["strict_pass"] for r in results)


def test_all_fault_types_and_ood_axes_appear():
    seen = {f for it in _all_items() for f in it["fault_set"]}
    assert seen == set(FAULT_TYPES)
    ood = _items("test_ood")
    assert any(len(it["fault_set"]) == 3 for it in ood)
    assert {it["ood_axis"] for it in ood} == {"held_out_combo", "severity", "three_faults"}
    assert any(contains_held_out_pair(it["fault_set"]) for it in ood)
    for split in ("train_sft", "dev"):
        for it in _items(split):
            assert 1 <= len(it["fault_set"]) <= 3
            assert not contains_held_out_pair(it["fault_set"])
    assert len(HELD_OUT_PAIRS) >= 3


def test_id_fault_count_mix():
    counts = [len(it["fault_set"]) for it in _items("train_sft", 80)]
    assert statistics.mean(c <= 2 for c in counts) >= 0.75
    assert any(c == 2 for c in counts)


def test_tight_limits_in_about_half():
    frac = statistics.mean(it["tight_limits"] for it in _all_items())
    assert 0.3 <= frac <= 0.7


def test_failure_state_keeps_latent_faults_active():
    checked = 0
    for it in _all_items():
        state = replay_to_failure(it)
        assert state.step_index == it["input"]["failure_step"]
        for f in it["hidden"]["faults"]:
            if f["fault"] == "pipette_cal_offset":
                assert state.pipettes[f["pipette"]].cal_factor == pytest.approx(f["factor"])
                checked += 1
            if f["fault"] == "temp_drift":
                assert any(d["active"] for d in state.latent_faults["temp_drift"])
                checked += 1
            if f["fault"] == "air_aspiration":
                assert state.latent_faults["air_aspiration"]
                checked += 1
    assert checked > 0


def test_alarm_faults_stop_before_the_end():
    for it in _all_items():
        if set(it["fault_set"]) & ALARM_FAULTS and "alarm" in it["input"]["operator_note"]:
            assert remaining_protocol(it)


# --------------------------------------------------------------------------- controls


def _ctl_empty(it):
    return {"diagnosis": [], "affected_wells": [], "recovery": []}


def _ctl_format(it):
    return {"diagnosis": [], "affected_wells": [], "recovery": [{"op": "wait", "seconds": 1}]}


def _ctl_unpatched(it):
    return {"diagnosis": [], "affected_wells": [], "recovery": remaining_protocol(it)}


def _ctl_diag_only(it):
    return {"diagnosis": it["gold"]["diagnosis"], "affected_wells": [], "recovery": []}


def _ctl_redo_everything(it):
    recovery = plan_recovery(replay_to_failure(it), it["input"], force_rebuild=list(it["input"]["well_targets"]))
    return {"diagnosis": it["gold"]["diagnosis"], "affected_wells": it["gold"]["affected_wells"], "recovery": recovery}


@pytest.mark.parametrize(
    "name,builder,max_mean",
    [
        ("empty", _ctl_empty, 0.02),
        ("format_only", _ctl_format, 0.15),
        ("unpatched", _ctl_unpatched, 0.40),
        ("diagnosis_without_recovery", _ctl_diag_only, 0.35),
        ("redo_everything", _ctl_redo_everything, 0.55),
    ],
)
def test_negative_controls_score_low(name, builder, max_mean):
    res = [verify_skill2(it, builder(it)) for it in _all_items()]
    assert statistics.mean(r["total"] for r in res) <= max_mean, name
    if name != "redo_everything":
        assert not any(r["strict_pass"] for r in res), name


def test_redo_everything_fails_under_tight_limits():
    tight = [it for it in _all_items() if it["tight_limits"] and it["targets"]["previously_good"]]
    assert tight
    assert not any(verify_skill2(it, _ctl_redo_everything(it))["strict_pass"] for it in tight)


def test_adversarial_outputs_are_rejected():
    for it in _items("dev")[:10]:
        for bad in (
            dict(it["oracle_output"], notes="ok"),
            json.dumps(it["oracle_output"]) + "{}",
            {"recovery": it["oracle_output"]["recovery"]},
        ):
            r = verify_skill2(it, bad)
            assert not r["parsed"] and r["total"] == 0.0


def test_refill_with_arbitrary_species_is_a_violation():
    it = _items("dev")[0]
    target = next(iter(it["input"]["well_targets"]))
    hack = {"op": "refill_reservoir", "well": target, "vol": 10, "species": {"NaCl": 1.0}}
    out = dict(it["oracle_output"], recovery=it["oracle_output"]["recovery"] + [hack])
    r = verify_skill2(it, out)
    assert r["n_hard_violations"] >= 1 and not r["strict_pass"]


# --------------------------------------------------------------------------- baselines


def test_heuristic_runs_and_scores_intermediate():
    res = [verify_skill2(it, heuristic_solve(it)) for it in _all_items()]
    assert all(r["parsed"] for r in res)
    assert statistics.mean(r["strict_pass"] for r in res) < 0.75
    assert 0.05 < statistics.mean(r["total"] for r in res) < 0.9


def test_teacher_beats_heuristic_without_hidden_truth():
    items = list(_items("dev"))[:12]
    stripped = [{k: v for k, v in it.items() if k in ("input",)} for it in items]
    teacher = [verify_skill2(it, teacher_solve(s)) for it, s in zip(items, stripped, strict=True)]
    heur = [verify_skill2(it, heuristic_solve(it)) for it in items]
    assert statistics.mean(r["total"] for r in teacher) > statistics.mean(r["total"] for r in heur)


# --------------------------------------------------------------------------- determinism


def test_determinism():
    for split, seed in (("dev", 4), ("test_ood", 9), ("train_grpo", 2)):
        a, b = generate_skill2_item(seed, split), generate_skill2_item(seed, split)
        assert json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)
        assert verify_skill2(a, heuristic_solve(a)) == verify_skill2(b, heuristic_solve(b))
        assert verify_skill2(a, a["oracle_output"]) == verify_skill2(b, b["oracle_output"])
