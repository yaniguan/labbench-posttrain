"""Adversarial probes against the training rewards (docs/posttrain/reward_ablation.md).

Every probe here was measured against the previous reward and scored at or near the maximum.
Under the patched rewards each one must score far below a correct answer.
"""
from __future__ import annotations

import json

import pytest
import torch

from labpt.rewards import (
    ordered_action_reward,
    ordered_action_reward_v3,
    schema_valid_actions,
    schema_valid_actions_v3,
    total_reward,
)
from posttrain.advantages import gdpo_advantages
from posttrain.scenarios import S2NLToIR, stable_coin

REF = [
    {"action": "aspirate", "params": {"volume_uL": 50, "well": "A1"}},
    {"action": "dispense", "params": {"volume_uL": 50, "well": "B1"}},
    {"action": "heat", "params": {"temperature_C": 37, "duration": "10 min"}},
    {"action": "aspirate", "params": {"volume_uL": 20, "well": "B1"}},
    {"action": "dispense", "params": {"volume_uL": 20, "well": "C1"}},
]
R = json.dumps(REF)


def _v3(pred) -> float:
    return ordered_action_reward_v3(json.dumps(pred) if not isinstance(pred, str) else pred, R)["total"]


def test_oracle_scores_one():
    assert _v3(REF) == pytest.approx(1.0)


def test_verb_skeleton_no_longer_scores():
    skeleton = [{"action": s["action"], "params": {}} for s in REF]
    assert ordered_action_reward(json.dumps(skeleton), R)["total"] == pytest.approx(0.70)  # old hole
    assert _v3(skeleton) == 0.0


def test_wrong_params_no_longer_score():
    wrong = [{"action": s["action"], "params": {k: (200 if isinstance(v, (int, float)) else "Z9") for k, v in s["params"].items()}} for s in REF]
    assert ordered_action_reward(json.dumps(wrong), R)["total"] == pytest.approx(0.70)
    assert _v3(wrong) == 0.0


def test_truncation_order_needs_coverage():
    old = ordered_action_reward(json.dumps(REF[:2]), R)
    new = ordered_action_reward_v3(json.dumps(REF[:2]), R)
    assert old["total"] > 0.64
    assert new["order_tau"] == pytest.approx(0.4)
    assert new["total"] < 0.5


def test_unknown_unit_key_bypass_closed():
    evil = json.dumps([{"action": "aspirate", "params": {"volume_mL": 1e9, "temperature_K": 1e6}}])
    assert schema_valid_actions(evil) == 1.0  # old hole
    assert schema_valid_actions_v3(evil) == 0.0
    assert _v3(evil) == 0.0


def test_out_of_bounds_and_extra_keys_rejected():
    assert schema_valid_actions_v3(json.dumps([{"action": "aspirate", "params": {"volume_uL": 1e9}}])) == 0.0
    assert schema_valid_actions_v3(json.dumps([{"action": "move", "params": {}}])) == 0.0  # required key
    assert schema_valid_actions_v3(json.dumps([{"action": "add", "params": {}, "note": "x"}])) == 0.0


def test_prose_wrapping_rejected():
    assert schema_valid_actions("Sure! " + R + " hope this helps") == 1.0  # old behaviour
    assert schema_valid_actions_v3("Sure! " + R + " hope this helps") == 0.0
    assert schema_valid_actions_v3("```json\n" + R + "\n```") == 1.0


def test_v1_skeleton_hole_documented_and_v3_closed():
    skeleton = json.dumps([{"action": s["action"], "params": {}} for s in REF])
    assert total_reward(skeleton, "protocol2actions", R, {}) == pytest.approx(2.0)
    assert total_reward(skeleton, "protocol2actions", R, {}, reward_version="v3") == 0.0


def test_training_targets_pass_closed_schema():
    # References that fail the gate (about 2%, mostly mis-parsed sub -100 C values) are dropped by the loader.
    sc = S2NLToIR()
    assert all(schema_valid_actions_v3(r["completion"]) == 1.0 for r in sc._load("train"))
    assert sc.n_dropped["train"] / (sc.n_dropped["train"] + len(sc._load("train"))) < 0.03


def test_pqa_abstain_cannot_beat_hedged_miss():
    from bioenvs.base import make_env

    env = make_env("pqa", split="test", seed=1, reward_version="v3")
    s = env.sample(0)
    wrong = next(c for c in s.info["choices"] if c != s.info["answer"])
    k = len(s.info["choices"])
    ab = env.score(s, "[ANSWER_START]ABSTAIN[ANSWER_END]")
    hedged = env.score(s, f"[ANSWER_START]{wrong} & 0[ANSWER_END]")
    right = env.score(s, f"[ANSWER_START]{s.info['answer']} & 90[ANSWER_END]")
    assert ab.components["calibration"] == pytest.approx(0.25 * (1 - (1 / k) ** 2))
    assert ab.components["calibration"] <= hedged.components["calibration"]
    assert ab.value <= hedged.value < right.value


def test_gdpo_gate_fixed_negative_and_std_floor():
    groups = torch.tensor([0, 0, 0, 0])
    primary = torch.tensor([0.9, 0.1, 0.5, 0.0])
    tiny = torch.tensor([0.501, 0.500, 0.500, 0.0])
    gate = torch.tensor([1.0, 1.0, 1.0, 0.0])
    adv = gdpo_advantages({"reward/p": primary, "reward/t": tiny}, groups, std_floor=0.05, gate=gate)
    assert adv[3].item() == pytest.approx(-1.0)
    no_floor = gdpo_advantages({"reward/t": tiny[:3]}, groups[:3])
    with_floor = gdpo_advantages({"reward/t": tiny[:3]}, groups[:3], std_floor=0.05)
    assert with_floor.abs().max() < 0.05 < no_floor.abs().max()
    all_fail = gdpo_advantages({"reward/p": primary}, groups, gate=torch.zeros(4))
    assert torch.all(all_fail == 0)


def test_random_control_is_deterministic():
    a = [stable_coin(0, "p", str(i)) for i in range(200)]
    assert a == [stable_coin(0, "p", str(i)) for i in range(200)]
    assert 0.35 < sum(a) / len(a) < 0.65


def test_stepbot_noop_and_liquid_redeclaration_gated():
    pytest.importorskip("stepbot")
    from posttrain.scenarios import S4DeviceCode

    sc = S4DeviceCode()
    row = sc.sft("train", 1)[0]
    assert sc.reward(row["completion"], row["meta"]).value == pytest.approx(1.0)
    noop = 'metadata = {"apiLevel": "2.16"}\n\ndef run(protocol):\n    pass\n'
    assert sc.reward(noop, row["meta"]).value == 0.0
    inflated = row["completion"].replace("volume=", "volume=9", 1)
    assert sc.reward(inflated, row["meta"]).value == 0.0


def test_schedule_reward_ignores_policy_claims():
    pytest.importorskip("labshift")
    from posttrain.scenarios import S3Scheduling

    sc = S3Scheduling()
    m = sc._meta("small:7", with_target=False)
    good = json.dumps(m["jobs"])
    assert sc.reward(good, m).components["gate"] in (0.0, 1.0)
    injected = json.dumps({"order": m["jobs"], "best_bound": 1, "status": "OPTIMAL"})
    assert sc.reward(injected, m).value == 0.0
    dup = json.dumps(m["jobs"][:-1] + m["jobs"][:1])
    assert sc.reward(dup, m).value == 0.0
