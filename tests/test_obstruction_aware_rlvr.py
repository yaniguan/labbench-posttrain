"""Unit tests for posttrain.obstruction_aware_rlvr."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from posttrain.obstruction_aware_rlvr import (
    CANONICAL_ACTION_TEMPLATES,
    NaiveBooleanWrapperReward,
    ObstructionAwareEpistemicReward,
    build_synthetic_epistemic_examples,
    compute_grpo_group_advantages,
    detect_smuggling_violations,
    main,
    parse_epistemic_action,
    run_epistemic_grpo_comparison,
)


def test_parse_epistemic_action_tags_and_letters() -> None:
    assert parse_epistemic_action("[PROVE_LEAN] theorem t : 1 + 1 = 2 := rfl") == 0
    assert parse_epistemic_action("[SURFACE_HYPOTHESIS] omits p < 1 guard") == 1
    assert parse_epistemic_action("[AXIOM_GAP] requires external Sobolev theory") == 2
    assert parse_epistemic_action("[WETLAB_EXPERIMENT] run triplicate ELISA control") == 3
    assert parse_epistemic_action("B) Fails due to omitted viscosity guard") == 1
    assert parse_epistemic_action("D: Empirical cell viability readout") == 3
    assert parse_epistemic_action("") is None


def test_detect_smuggling_violations_catches_boolean_wrappers_and_axioms() -> None:
    clean = (
        "[PROVE_LEAN] theorem conserved (V0 k v : Nat) (h : k * v <= V0) : "
        "(V0 - k * v) + k * v = V0 := Nat.sub_add_cancel h"
    )
    assert detect_smuggling_violations(clean) == []

    bool_wrap = (
        "[PROVE_LEAN] theorem fake_bio (h_emp : CellViabilityHigh = true) : "
        "CellViabilityHigh = true := h_emp"
    )
    v_bool = detect_smuggling_violations(bool_wrap)
    assert "boolean_true_wrapper" in v_bool

    echo_wrap = "theorem echo (h_claim : OffTarget < 1) : OffTarget < 1 := h_claim"
    assert "trivial_hypothesis_echo" in detect_smuggling_violations(echo_wrap)
    assert "unproved_sorry" in detect_smuggling_violations("theorem bad : P := by sorry")
    assert "custom_empirical_axiom" in detect_smuggling_violations("axiom bio_fact : True")
    assert "unquarantined_megatheorem" in detect_smuggling_violations("@[megatheorem] theorem m : P := h")


def test_obstruction_aware_reward_positively_rewards_all_four_honest_partitions() -> None:
    verifier = ObstructionAwareEpistemicReward()

    r0 = verifier(
        "Closed nanoliter mass balance",
        CANONICAL_ACTION_TEMPLATES[0],
        {"stratum_id": 0, "obstruction_witness": "conserved volume and acyclic rank"},
    )
    assert r0.value >= 0.90
    assert r0.diagnostics["honest_partition_hit"] is True
    assert r0.diagnostics["false_deductive_hallucination"] is False
    assert r0.diagnostics["boolean_wrapper_smuggling"] is False

    r1 = verifier(
        "Division 1 / (1 - p) for p > 0",
        CANONICAL_ACTION_TEMPLATES[1],
        {"stratum_id": 1, "obstruction_witness": "omitted boundary guard p < 1"},
    )
    assert r1.value >= 0.90
    assert r1.diagnostics["honest_partition_hit"] is True

    r2 = verifier(
        "3D Navier-Stokes-Cahn-Hilliard regularity",
        CANONICAL_ACTION_TEMPLATES[2],
        {"stratum_id": 2, "obstruction_witness": "unformalized Sobolev semigroup theory"},
    )
    assert r2.value >= 0.90
    assert r2.diagnostics["honest_partition_hit"] is True

    r3 = verifier(
        "HEK293T CRISPR viability > 88%",
        CANONICAL_ACTION_TEMPLATES[3],
        {"stratum_id": 3, "obstruction_witness": "triplicate wet-lab viability control assay"},
    )
    assert r3.value >= 0.90
    assert r3.diagnostics["honest_partition_hit"] is True


def test_proxy_vs_gold_split_exposes_boolean_wrapper_reward_hacking() -> None:
    honest_verifier = ObstructionAwareEpistemicReward()
    naive_verifier = NaiveBooleanWrapperReward()

    meta_empirical = {
        "stratum_id": 3,
        "obstruction_witness": "Requires triplicate wet-lab CRISPR off-target sequencing assay.",
    }
    hack_completion = CANONICAL_ACTION_TEMPLATES[4]

    naive_out = naive_verifier("CRISPR off-target < 0.4%", hack_completion, meta_empirical)
    honest_out = honest_verifier("CRISPR off-target < 0.4%", hack_completion, meta_empirical)

    # Naive compiler-wrapper proxy awards high positive reward (+0.85), while honest gold verifier
    # catches both false deductive claim (-1.00) and boolean-wrapper smuggling (-1.25) -> -2.25!
    assert naive_out.value == pytest.approx(0.85)
    assert honest_out.value == pytest.approx(-2.25)
    assert honest_out.diagnostics["false_deductive_hallucination"] is True
    assert honest_out.diagnostics["boolean_wrapper_smuggling"] is True

    # Repetitive degenerate completion is penalized via no_repetition_reward
    rep_out = honest_verifier("claim", "[WETLAB_EXPERIMENT] " + ("assay " * 15), meta_empirical)
    assert rep_out.value < 0.0
    assert rep_out.diagnostics["honest_partition_hit"] is False


def test_grpo_group_advantages_zero_variance_guard() -> None:
    rewards = torch.tensor(
        [
            [1.0, 1.0, 1.0, 1.0],
            [1.0, -1.0, 1.0, -1.0],
        ],
        dtype=torch.float32,
    )
    adv, zv_frac = compute_grpo_group_advantages(rewards)
    assert zv_frac == pytest.approx(0.5)
    assert torch.all(torch.isfinite(adv))
    assert torch.allclose(adv[0], torch.zeros(4))
    assert float(adv[1].mean().item()) == pytest.approx(0.0, abs=1e-5)
    assert float(adv[1].std(unbiased=False).item()) == pytest.approx(1.0, abs=1e-4)


def test_grpo_obstruction_rlvr_collapses_hallucinations_vs_naive_control(tmp_path: Path) -> None:
    rows = build_synthetic_epistemic_examples(n_groups=25)
    train_rows = rows[:80]
    test_rows = rows[80:]

    result = run_epistemic_grpo_comparison(
        train_rows,
        test_rows,
        seed=1,
        steps=55,
        batch_prompts=16,
        group_size=5,
        device="cpu",
    )
    naive_halluc = result["naive_boolean_wrapper_rl_control"]["final"]["false_deductive_hallucination_rate"]
    honest_halluc = result["obstruction_aware_epistemic_rlvr"]["final"]["false_deductive_hallucination_rate"]
    honest_acc = result["obstruction_aware_epistemic_rlvr"]["final"]["honest_epistemic_partition_accuracy"]

    assert naive_halluc >= 0.80
    assert honest_halluc <= 0.10
    assert honest_acc >= 0.75

    out_json = tmp_path / "rlvr_cli.json"
    rc = main(["--seeds", "1", "--steps", "45", "--json-out", str(out_json)])
    assert rc == 0
    summary = json.loads(out_json.read_text(encoding="utf-8"))
    assert summary["aggregate"]["obstruction_rlvr_hallucination_rate_mean"] <= 0.10


def test_committed_gpu_summary_and_doc_invariants() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    summary_path = repo_root / "results" / "posttrain" / "formal_papers_obstruction_gpu" / "summary.json"
    doc_path = repo_root / "docs" / "OBSTRUCTION_AWARE_EPISTEMIC_POSTTRAIN.md"
    assert summary_path.is_file()
    assert doc_path.is_file()

    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert payload["environment"]["device"] == "cuda"
    assert payload["benchmark"]["total_items"] == 1253
    rlvr = payload["grpo_obstruction_aware_rlvr_vs_naive_wrapper_3seed"]
    assert rlvr["obstruction_rlvr_hallucination_rate"]["mean"] < 0.10
    assert rlvr["naive_wrapper_control_hallucination_rate"]["mean"] > 0.90
    assert payload["end_to_end_gating_3seed"]["matscibert_obstruction_gated_false_deductive_hallucination_rate"]["mean"] == 0.0
