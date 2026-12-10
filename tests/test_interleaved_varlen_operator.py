"""Unit & CPU smoke tests for interleaved `protocol-trajectory/v1` + `cu_seqlens` Operator SFT -> GDPO."""
from __future__ import annotations

from pathlib import Path
import pytest

from posttrain import protocol_interleave as pil
from posttrain.trajectory_rlvr import (
    build_scheduling_prompt,
    parse_rendered_trajectory,
    score_trajectory_completion,
)
from scripts.posttrain.run_interleaved_varlen_operator_gpu import main as run_interleaved_main


def _sample_graphs():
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
    cmp = pil.compare_serial_vs_interleaved([g1, g2], deck_slots=6, trajectory_id="traj_test")
    return [g1, g2], cmp


def test_oracle_trajectory_roundtrip_scores_perfect_compliance() -> None:
    graphs, cmp = _sample_graphs()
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


def test_adversarial_arm_collision_and_duration_spoof_are_penalized() -> None:
    graphs, cmp = _sample_graphs()
    oracle_txt = pil.render_trajectory_text(cmp["interleaved"])

    # Force all timestamps to [00:00:00-00:00:01] to spoof makespan & collide on arm=1
    spoof_lines = []
    for ln in oracle_txt.splitlines():
        if ln.startswith("["):
            spoof_lines.append("[00:00:00-00:00:01]" + ln[ln.index("]") + 1 :])
        else:
            spoof_lines.append(ln)
    spoof_txt = "\n".join(spoof_lines)

    scored = score_trajectory_completion(spoof_txt, graphs, serial_makespan_s=cmp["serial_makespan_s"], deck_slots=6)
    assert scored.diagnostics["strict_valid"] is False
    assert scored.diagnostics["n_violations"] >= 2
    assert scored.components["makespan_efficiency"] == 0.0
    assert scored.components["constraint_compliance"] < 0.50


def test_partial_trajectory_missing_entire_protocol_does_not_crash() -> None:
    graphs, cmp = _sample_graphs()
    oracle_txt = pil.render_trajectory_text(cmp["interleaved"])
    # Drop every event belonging to P2 so P_B has zero events in traj.events
    partial_lines = [ln for ln in oracle_txt.splitlines() if " P2." not in ln]
    partial_txt = "\n".join(partial_lines)

    scored = score_trajectory_completion(partial_txt, graphs, serial_makespan_s=cmp["serial_makespan_s"], deck_slots=6)
    assert scored.parsed is True
    assert scored.diagnostics["strict_valid"] is False
    assert any("missing op P_B#" in v for v in scored.diagnostics["violations"])
    assert 0.0 < scored.components["op_coverage"] < 1.0


def test_scheduling_prompt_and_cpu_smoke_end_to_end(tmp_path: Path) -> None:
    prompt = build_scheduling_prompt(
        [{"protocol_id": "P_1", "clean_steps": ["Add 10 uL buffer.", "Incubate 5 min at 37 C."]}],
        deck_slots=6,
        trajectory_id="traj_0001",
    )
    assert "protocol-trajectory/v1" in prompt
    assert "P1 = P_1" in prompt

    summary = run_interleaved_main(
        [
            "--smoke",
            "--out-dir",
            str(tmp_path / "results"),
            "--checkpoint-root",
            str(tmp_path / "ckpts"),
        ]
    )
    assert summary["aggregated"]["varlen_cuseqlens_traj_sft"]["fwd_leakage"]["mean"] == pytest.approx(0.0, abs=1e-5)
    assert summary["aggregated"]["varlen_cuseqlens_traj_sft"]["bwd_leakage"]["mean"] == pytest.approx(0.0, abs=1e-5)
    assert (tmp_path / "results" / "summary.md").is_file()
    assert (tmp_path / "results" / "summary.json").is_file()
