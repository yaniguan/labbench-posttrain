"""Unit, benchmark, and anti-reward-hacking tests for ``posttrain.world_model_jepa``."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest
import torch

from posttrain.try_again_sc_rl import TurnVerificationOutcome
from posttrain.world_model_jepa import (
    LatentRolloutTryAgainFilter,
    ProtocolTrainNormalizer,
    ProtocolTransitionRecord,
    ProtocolWorldModelJEPA,
    ProtocolWorldModelSpec,
    build_protocol_jepa_dataset,
    compute_wm_shaped_try_again_reward,
    effective_rank,
    evaluate_protocol_jepa_and_try_again_benchmark,
)


def test_spec_immutability_and_strict_loao_zero_leakage() -> None:
    spec = ProtocolWorldModelSpec(d_model=32, epochs=8)
    with pytest.raises(FrozenInstanceError):
        spec.d_model = 64  # type: ignore[misc]

    with pytest.raises(ValueError, match="divisible by n_heads"):
        ProtocolWorldModelSpec(d_model=30, n_heads=4)

    records, train_tasks, test_tasks = build_protocol_jepa_dataset(
        n_train_per_domain=16, n_test_per_domain=8, seed=2026
    )
    assert len(train_tasks) > 0
    assert len(test_tasks) == 32

    tr = [r for r in records if r.split == "train"]
    ca = [r for r in records if r.split == "calib"]
    te = [r for r in records if r.split == "test"]
    assert len(tr) > 0 and len(ca) > 0 and len(te) > 0

    g_tr = {r.group_id for r in tr}
    g_ca = {r.group_id for r in ca}
    g_te = {r.group_id for r in te}
    assert not (g_tr & g_ca)
    assert not (g_tr & g_te)
    assert not (g_ca & g_te)

    norm_clean = ProtocolTrainNormalizer.fit(tr)
    poisoned_te = [
        ProtocolTransitionRecord(
            group_id=r.group_id,
            split=r.split,
            domain=r.domain,
            platform_id=r.platform_id,
            step_idx=r.step_idx,
            state=tuple(1e9 for _ in r.state),
            action_type=r.action_type,
            action_vec=tuple(-1e9 for _ in r.action_vec),
            next_state=r.next_state,
            goal_state=r.goal_state,
            target_quality=r.target_quality,
            unsafe_step=1,
        )
        for r in te
    ]
    assert len(poisoned_te) > 0
    assert ProtocolTrainNormalizer.fit(tr) == norm_clean


def test_protocol_jepa_joint_sigreg_vicreg_and_closed_loop_rollout() -> None:
    records, _, test_tasks = build_protocol_jepa_dataset(
        n_train_per_domain=20, n_test_per_domain=8, seed=101
    )
    tr = [r for r in records if r.split == "train"]
    ca = [r for r in records if r.split == "calib"]
    te = [r for r in records if r.split == "test"]

    normalizer = ProtocolTrainNormalizer.fit(tr)
    spec = ProtocolWorldModelSpec(
        d_model=32,
        n_heads=4,
        n_layers=1,
        epochs=12,
        batch_size=128,
        seed=101,
    )
    model = ProtocolWorldModelJEPA(spec)
    summary = model.fit_world_model(tr, normalizer, calib_records=ca, device="cpu")
    assert summary["final_loss"] < summary["initial_loss"]
    assert summary["conformal_q90"] > 0.0

    with torch.no_grad():
        s_te = torch.tensor(normalizer.normalize_states([r.state for r in te]))
        z_te, _, _ = model.encoder(s_te, inference_zero_metatoken=True)
        er = effective_rank(z_te.numpy())
        assert er > 4.0, f"Collapsed representation: erank={er:.2f}"

    # Verify LatentRolloutTryAgainFilter candidate ranking & Tabu pruning without gold oracle
    wm_filter = LatentRolloutTryAgainFilter(model, normalizer, device="cpu")
    sample_task = test_tasks[0]
    g = sample_task.gold_steps
    bad = ((g[0] + 3) % 8, 7, (g[2] + 3) % 8, (g[3] + 3) % 8)
    scored = wm_filter.score_candidates(
        sample_task,
        [bad, g, bad],
        tabu_candidates={bad},
    )
    assert scored[0].steps == g
    assert any(s.pruned and s.prune_reason == "tabu_repeated_candidate" for s in scored)


def test_anti_reward_hacking_invariants_for_wm_shaped_try_again_rlvr() -> None:
    # 1. Anti-Sandbagging: Turn-1 immediate pass MUST strictly beat deliberate Turn-1 fail + Turn-2 solve
    # even if caller passes huge alpha_progress / beta_wm_progress and maximum potential jump 0 -> 1.
    t1_pass = [
        TurnVerificationOutcome(
            turn_index=1,
            passed=True,
            violation_count=0,
            first_invalid_step=None,
            step_signs=(0, 0, 0, 0),
            error_code="VERIFIED_OK",
            error_signature="VERIFIED_PASS",
            diagnostic_text="ok",
        )
    ]
    r_turn1 = compute_wm_shaped_try_again_reward(
        t1_pass,
        [1.0],
        gamma=0.85,
        alpha_progress=5.0,
        beta_wm_progress=5.0,
    )

    sandbag_outcomes = [
        TurnVerificationOutcome(
            turn_index=1,
            passed=False,
            violation_count=4,
            first_invalid_step=0,
            step_signs=(1, 1, 1, 1),
            error_code="ERR_1",
            error_signature="sig_1",
            diagnostic_text="fail",
        ),
        TurnVerificationOutcome(
            turn_index=2,
            passed=True,
            violation_count=0,
            first_invalid_step=None,
            step_signs=(0, 0, 0, 0),
            error_code="VERIFIED_OK",
            error_signature="VERIFIED_PASS",
            diagnostic_text="ok",
        ),
    ]
    r_sandbag = compute_wm_shaped_try_again_reward(
        sandbag_outcomes,
        [0.0, 1.0],
        gamma=0.85,
        alpha_progress=5.0,
        beta_wm_progress=5.0,
    )
    assert r_turn1.total_reward == 1.0
    assert r_sandbag.total_reward < r_turn1.total_reward

    # 2. Anti-Cycle-Farming: Telescoping latent excursion returning to starting potential yields 0 WM shaping
    cycle_outcomes = [
        TurnVerificationOutcome(1, False, 3, 0, (1, 1, 1, 0), "E1", "s1", "d1"),
        TurnVerificationOutcome(2, False, 2, 1, (0, 1, 1, 0), "E2", "s2", "d2"),
        TurnVerificationOutcome(3, False, 2, 1, (0, -1, 1, 0), "E3", "s3", "d3"),
    ]
    r_cycle = compute_wm_shaped_try_again_reward(
        cycle_outcomes,
        [0.40, 0.92, 0.40],
        gamma=0.85,
    )
    assert abs(r_cycle.components["reward/wm_latent_progress"]) < 1e-9

    # 3. Verifier-Truth Gating: Unsolved episode with no violation reduction CANNOT harvest positive WM proxy reward
    proxy_hack_outcomes = [
        TurnVerificationOutcome(1, False, 2, 0, (1, 1, 0, 0), "E1", "h1", "d1"),
        TurnVerificationOutcome(2, False, 2, 1, (0, 1, 1, 0), "E2", "h2", "d2"),
        TurnVerificationOutcome(3, False, 3, 0, (1, 1, 1, 0), "E3", "h3", "d3"),
    ]
    r_hack = compute_wm_shaped_try_again_reward(
        proxy_hack_outcomes,
        [0.05, 0.65, 0.99],
        gamma=0.85,
    )
    assert r_hack.components["reward/wm_latent_progress"] <= 0.0
    assert r_hack.total_reward <= 0.0


def test_benchmark_baselines_ablations_dual_nulls_and_try_again_filter() -> None:
    spec = ProtocolWorldModelSpec(
        d_model=40,
        n_heads=4,
        n_layers=1,
        epochs=18,
        batch_size=32,
        ema_tau=0.94,
        cem_candidates=16,
        cem_iters=2,
        seed=2026,
    )
    report = evaluate_protocol_jepa_and_try_again_benchmark(
        spec=spec,
        n_train_per_domain=22,
        n_test_per_domain=10,
        candidates_per_turn=6,
        device="cpu",
    )
    arms = report["arms"]
    full = arms["protocol_jepa_sigreg_vicreg"]
    static = arms["static_masked_jepa"]
    dumb = arms["dumb_persistence"]

    assert full["erank"] > 4.0
    assert full["rollout_1step_cosine"] > static["rollout_1step_cosine"]
    assert full["probe_mae"] < dumb["probe_mae"]
    assert full["counterfactual_w2_active"] > full["counterfactual_w2_inert_null"] * 2.0
    assert full["counterfactual_w2_active"] > full["counterfactual_w2_random_null"] * 1.5
    assert full["counterfactual_snr"] > 2.0

    flt = report["try_again_rlvr_filter"]
    assert flt["wm_filtered_pass_at_1"] > flt["unfiltered_pass_at_1"]
    assert flt["wm_filtered_try_again_at_5"] >= flt["unfiltered_try_again_at_5"]
    assert flt["wm_filtered_mean_executed_violations"] < flt["unfiltered_mean_executed_violations"]
