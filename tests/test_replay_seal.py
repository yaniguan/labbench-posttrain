"""Sealed episode records verified by deterministic replay (`posttrain.replay_seal`)."""
from __future__ import annotations

import copy

import pytest

from posttrain import protocol_interleave as pil
from posttrain.replay_seal import (
    ReplayMismatch,
    ReplayVerifier,
    digest,
    replay_episode,
    seal_record,
    verify_record,
)
from posttrain.trajectory_rlvr import (
    make_replay_verified_trajectory_reward_fn,
    score_trajectory_completion,
    seal_trajectory_rollout,
)


def counter_checker(inputs, actions):
    """Toy deterministic task: add the actions, pass if the total hits the target."""
    total, seen = 0, []
    for a in actions:
        total += int(a)
        seen.append(total)
    return seen, {"reward": float(total == inputs["target"]), "total": total}


def _resign(record):
    body = {k: v for k, v in record.items() if k != "sha256"}
    return {**body, "sha256": digest(body)}


def test_seal_and_verify_roundtrip():
    rec = replay_episode({"target": 3}, [1, 2], counter_checker)
    assert rec["observations"] == [1, 3]
    assert verify_record(rec, counter_checker, expected_inputs={"target": 3}) == {"reward": 1.0, "total": 3}
    assert rec == seal_record({"target": 3}, (1, 2), [1, 3], {"reward": 1.0, "total": 3})


def test_edit_without_new_digest_is_rejected():
    rec = replay_episode({"target": 3}, [1, 1], counter_checker)
    rec["outcome"]["reward"] = 1.0
    with pytest.raises(ReplayMismatch) as err:
        verify_record(rec, counter_checker)
    assert err.value.reason == "digest"


def test_resealed_reward_tamper_is_rejected_by_replay():
    rec = replay_episode({"target": 3}, [1, 1], counter_checker)
    rec["outcome"]["reward"] = 1.0
    with pytest.raises(ReplayMismatch) as err:
        verify_record(_resign(rec), counter_checker)
    assert err.value.reason == "outcome"


def test_resealed_action_tamper_is_rejected_by_replay():
    rec = replay_episode({"target": 3}, [1, 2], counter_checker)
    rec["actions"] = [3]
    with pytest.raises(ReplayMismatch) as err:
        verify_record(_resign(rec), counter_checker)
    assert err.value.reason == "observations"


def test_record_bound_to_host_inputs():
    easy = replay_episode({"target": 2}, [1, 1], counter_checker)
    with pytest.raises(ReplayMismatch) as err:
        verify_record(easy, counter_checker, expected_inputs={"target": 3})
    assert err.value.reason == "inputs"


def test_malformed_and_non_json_records():
    with pytest.raises(ReplayMismatch):
        verify_record({"outcome": {"reward": 1.0}}, counter_checker)
    with pytest.raises(ReplayMismatch) as err:
        seal_record({"x": float("nan")}, [], [], {})
    assert err.value.reason == "not_canonical_json"
    rec = replay_episode({"target": 3}, [1, 2], counter_checker)
    rec["actions"] = ["not a number"]
    with pytest.raises(ReplayMismatch) as err:
        verify_record(_resign(rec), counter_checker)
    assert err.value.reason == "replay_error"


def test_verifier_counts_rejections_and_scores_zero():
    v = ReplayVerifier(counter_checker)
    good = replay_episode({"target": 3}, [1, 2], counter_checker)
    bad = copy.deepcopy(replay_episode({"target": 3}, [1, 1], counter_checker))
    bad["outcome"]["reward"] = 1.0
    assert v.reward(good) == 1.0
    assert v.reward(_resign(bad)) == 0.0
    assert v.reward(bad) == 0.0
    assert v.counts == {"verified": 1, "rejected": 2, "reasons": {"outcome": 1, "digest": 1}}


def _trajectory_problem():
    g1 = pil.build_protocol_graph("P_A", ["Pipette 100 uL cell suspension into microfuge tube.",
                                          "Incubate at 37 C for 10 min.", "Centrifuge at 3000 x g for 5 min."])
    g2 = pil.build_protocol_graph("P_B", ["Add 50 uL TMB substrate and mix gently.",
                                          "Incubate in the dark for exactly 5 min.",
                                          "Add 50 uL stop solution immediately to quench reaction."])
    cmp = pil.compare_serial_vs_interleaved([g1, g2], deck_slots=6, trajectory_id="t0")
    reg = {"t0": {"graphs": [g1, g2], "serial_makespan_s": cmp["serial_makespan_s"], "deck_slots": 6}}
    return reg, pil.render_trajectory_text(cmp["interleaved"])


def test_trajectory_reward_from_sealed_record_matches_direct_score():
    reg, oracle = _trajectory_problem()
    fn = make_replay_verified_trajectory_reward_fn(reg)
    direct = score_trajectory_completion(oracle, reg["t0"]["graphs"], serial_makespan_s=reg["t0"]["serial_makespan_s"])
    out = fn("prompt", oracle, {"trajectory_id": "t0"})
    assert out.diagnostics["replay_verified"] is True
    assert out.value == pytest.approx(direct.value) and out.value > 0.5
    shipped = seal_trajectory_rollout(reg, "t0", oracle)
    assert fn("prompt", oracle, {"trajectory_id": "t0", "sealed_record": shipped}).value == pytest.approx(direct.value)
    assert fn.verifier.counts["rejected"] == 0


def test_trajectory_tampered_records_score_zero_and_are_counted():
    reg, oracle = _trajectory_problem()
    fn = make_replay_verified_trajectory_reward_fn(reg)
    partial = "\n".join(ln for ln in oracle.splitlines() if " P2." not in ln)

    inflated = seal_trajectory_rollout(reg, "t0", partial)
    inflated["outcome"]["reward"] = 1.0
    out = fn("prompt", partial, {"trajectory_id": "t0", "sealed_record": _resign(inflated)})
    assert out.value == 0.0 and out.diagnostics["replay_verified"] is False

    swapped = seal_trajectory_rollout(reg, "t0", oracle)
    assert fn("prompt", partial, {"trajectory_id": "t0", "sealed_record": swapped}).value == 0.0

    other_action = seal_trajectory_rollout(reg, "t0", partial)
    other_action["actions"] = [oracle]
    assert fn("prompt", oracle, {"trajectory_id": "t0", "sealed_record": _resign(other_action)}).value == 0.0

    easier = seal_trajectory_rollout(reg, "t0", oracle)
    easier["inputs"]["serial_makespan_s"] *= 10
    assert fn("prompt", oracle, {"trajectory_id": "t0", "sealed_record": _resign(easier)}).value == 0.0

    assert fn.verifier.counts["rejected"] == 4
    assert fn.verifier.counts["reasons"] == {"outcome": 1, "completion": 1, "observations": 1, "inputs": 1}
