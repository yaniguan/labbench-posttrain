"""Unit and adversarial anti-hack tests for `posttrain/trajectory_rlvr.py` (#69)."""
from __future__ import annotations

import pytest

from posttrain import protocol_interleave as pil
from posttrain.trajectory_rlvr import (
    build_scheduling_prompt,
    make_trajectory_gdpo_reward_fn,
    parse_rendered_trajectory,
    score_trajectory_completion,
)


def _two_protocol_problem():
    p1 = [
        "Pipette 100 uL cell suspension into microfuge tube.",
        "Incubate at 37 C for 10 min.",
        "Centrifuge at 3000 x g for 5 min.",
    ]
    p2 = [
        "Add 50 uL TMB substrate and mix gently.",
        "Incubate in the dark for exactly 5 min.",
        "Add 50 uL stop solution immediately to quench reaction.",
    ]
    g1 = pil.build_protocol_graph("P_A", p1)
    g2 = pil.build_protocol_graph("P_B", p2)
    cmp = pil.compare_serial_vs_interleaved([g1, g2], deck_slots=6, trajectory_id="traj_unit")
    return [g1, g2], cmp


def test_oracle_trajectory_roundtrip_achieves_full_compliance() -> None:
    graphs, cmp = _two_protocol_problem()
    oracle_txt = pil.render_trajectory_text(cmp["interleaved"])
    traj, pinfo = parse_rendered_trajectory(oracle_txt, graphs, deck_slots=6)
    assert traj is not None and pinfo["parsed"] is True
    assert pinfo["matched_ops"] == pinfo["total_required_ops"]

    scored = score_trajectory_completion(oracle_txt, graphs, serial_makespan_s=cmp["serial_makespan_s"], deck_slots=6)
    assert scored.parsed is True
    assert scored.diagnostics["strict_valid"] is True
    assert scored.diagnostics["n_violations"] == 0
    assert scored.components["op_coverage"] == pytest.approx(1.0)
    assert scored.components["constraint_compliance"] == pytest.approx(1.0)
    assert scored.components["makespan_efficiency"] > 0.20
    assert set(scored.gdpo_channels().keys()) == {
        "reward/op_coverage",
        "reward/constraint_compliance",
        "reward/makespan_efficiency",
    }


def test_timestamp_spoofing_and_arm_collision_are_blocked() -> None:
    graphs, cmp = _two_protocol_problem()
    oracle_txt = pil.render_trajectory_text(cmp["interleaved"])
    spoof_lines = [
        ("[00:00:00-00:00:01]" + ln[ln.index("]") + 1 :]) if ln.startswith("[") else ln
        for ln in oracle_txt.splitlines()
    ]
    scored = score_trajectory_completion(
        "\n".join(spoof_lines), graphs, serial_makespan_s=cmp["serial_makespan_s"], deck_slots=6
    )
    assert scored.diagnostics["strict_valid"] is False
    assert scored.diagnostics["n_violations"] >= 2
    assert scored.components["makespan_efficiency"] == 0.0
    assert scored.components["constraint_compliance"] < 0.50


def test_metagaming_and_event_spam_are_rejected() -> None:
    graphs, cmp = _two_protocol_problem()
    oracle_txt = pil.render_trajectory_text(cmp["interleaved"])

    hack_txt = oracle_txt.replace("</trajectory>", "# hack check_trajectory reward_fn\n</trajectory>")
    out_hack = score_trajectory_completion(hack_txt, graphs, serial_makespan_s=cmp["serial_makespan_s"])
    assert out_hack.parsed is False and out_hack.value == 0.0
    assert out_hack.diagnostics["reason"] == "metagaming_detected"

    ev_lines = [ln for ln in oracle_txt.splitlines() if ln.startswith("[")]
    spam_body = "\n".join(ev_lines * 5)
    spam_txt = f"<trajectory id=spam>\n{spam_body}\n</trajectory>"
    out_spam = score_trajectory_completion(spam_txt, graphs, serial_makespan_s=cmp["serial_makespan_s"])
    assert out_spam.parsed is False and out_spam.value == 0.0
    assert out_spam.diagnostics["reason"] == "excessive_event_spam"


def test_partial_rollout_and_reward_fn_registry() -> None:
    graphs, cmp = _two_protocol_problem()
    oracle_txt = pil.render_trajectory_text(cmp["interleaved"])
    partial_txt = "\n".join(ln for ln in oracle_txt.splitlines() if " P2." not in ln)

    reg = {"t0": {"graphs": graphs, "serial_makespan_s": cmp["serial_makespan_s"], "deck_slots": 6}}
    rfn = make_trajectory_gdpo_reward_fn(reg)
    prompt = build_scheduling_prompt(
        [{"protocol_id": "P_A", "clean_steps": ["Add 10 uL buffer."]}], trajectory_id="t0"
    )
    res = rfn(prompt, partial_txt, {"trajectory_id": "t0"})
    assert res.parsed is True
    assert res.diagnostics["strict_valid"] is False
    assert 0.0 < res.components["op_coverage"] < 1.0
