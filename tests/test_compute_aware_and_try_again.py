"""Comprehensive tests for Compute-Aware 1M Hybrid Serving, CISPO+GDPO, and Try-Again@5 RL."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from posttrain.compute_aware_serving import (
    ONE_MILLION_TOKENS,
    Hybrid1MArchConfig,
    Hybrid1MSingleGPUEngine,
    RobotServingQuery,
    TieredRobotServingEngine,
    cispo_policy_loss,
    compute_aware_gdpo_advantages,
    compute_aware_rlvr_reward,
    gated_deltanet_step_exact,
    main as serving_cli_main,
    ppo_clipped_policy_loss,
    profile_1m_memory_and_flops,
)
from posttrain.try_again_sc_rl import (
    CoScientistMultiTurnPolicy,
    CoScientistTryAgainHarness,
    MultiTurnSelfCorrectionTrainer,
    PrefixRollbackTryAgainDecoder,
    TurnVerificationOutcome,
    build_scientific_try_again_suite,
    compute_multiturn_try_again_reward,
    main as try_again_cli_main,
    verify_scientific_hypothesis,
)


def test_qwen4_35b_a3b_analytical_1m_vram_and_32x_kv_compression() -> None:
    cfg = Hybrid1MArchConfig.qwen4_35b_a3b()
    assert cfg.num_deltanet_layers == 48
    assert cfg.num_qsa_layers == 16

    p_4k = profile_1m_memory_and_flops(cfg, seq_len=4096)
    p_1m = profile_1m_memory_and_flops(cfg, seq_len=ONE_MILLION_TOKENS)

    # Gated DeltaNet recurrent state is strictly O(1) invariant to sequence length
    assert p_4k.deltanet_state_gib == pytest.approx(p_1m.deltanet_state_gib, abs=1e-9)
    assert p_1m.deltanet_state_gib == pytest.approx(0.046875, abs=1e-5)

    # ~8.09 GiB sparse INT4 KV vs >256 GiB dense BF16 KV -> >32x KV compression
    assert 7.8 <= p_1m.sparse_kv_full_1m_gib <= 8.5
    assert p_1m.dense_bf16_kv_gib > 256.0
    assert p_1m.kv_compression_ratio_vs_dense > 32.0
    assert p_1m.gpu_kv_compression_with_mflash_vs_dense > 100.0
    assert p_1m.fits_single_24gb_gpu_with_mflash is True
    assert p_1m.fits_single_24gb_gpu_all_resident is True
    assert p_1m.fits_single_48gb_gpu_all_resident is True


def test_gated_deltanet_exact_householder_recurrence_and_o1_state() -> None:
    torch.manual_seed(7)
    bsz, heads, d = 2, 3, 16
    s_prev = torch.randn(bsz, heads, d, d)
    q_t = torch.randn(bsz, heads, d)
    k_t = torch.nn.functional.normalize(torch.randn(bsz, heads, d), dim=-1)
    v_t = torch.randn(bsz, heads, d)
    alpha_t = torch.sigmoid(torch.randn(bsz, heads))
    beta_t = torch.sigmoid(torch.randn(bsz, heads))

    out_fast, s_fast = gated_deltanet_step_exact(s_prev, q_t, k_t, v_t, alpha_t, beta_t)

    # Explicit dense matrix formula: S_t = alpha_t * S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T
    eye = torch.eye(d).view(1, 1, d, d)
    a = alpha_t.view(bsz, heads, 1, 1)
    b = beta_t.view(bsz, heads, 1, 1)
    kk_t = torch.matmul(k_t.unsqueeze(-1), k_t.unsqueeze(-2))
    vk_t = torch.matmul(v_t.unsqueeze(-1), k_t.unsqueeze(-2))
    s_ref = a * torch.matmul(s_prev, eye - b * kk_t) + b * vk_t
    out_ref = torch.matmul(s_ref, q_t.unsqueeze(-1)).squeeze(-1)

    assert s_fast.shape == (bsz, heads, d, d)
    assert torch.allclose(s_fast, s_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_fast, out_ref, atol=1e-5, rtol=1e-5)

    # Live Hybrid1MSingleGPUEngine scaling & MFlashKV page eviction check
    cfg = Hybrid1MArchConfig.compact_runtime(
        num_layers=4,
        hidden_size=64,
        mflash_gpu_window_tokens=128,
        page_size=32,
    )
    engine = Hybrid1MSingleGPUEngine(cfg)
    records = engine.benchmark_empirical_scaling(context_lengths=(64, 256, 512), chunk_size=128)
    assert records[0]["deltanet_state_bytes"] == records[1]["deltanet_state_bytes"]
    assert records[1]["deltanet_state_bytes"] == records[2]["deltanet_state_bytes"]
    assert records[2]["mflash_evicted_pages"] > 0
    assert records[2]["mflash_prefetched_pages"] > 0


def test_tiered_robot_serving_router_state_reuse_and_cascade() -> None:
    cfg = Hybrid1MArchConfig.compact_runtime(num_layers=4, hidden_size=64)
    engine = Hybrid1MSingleGPUEngine(cfg)
    router = TieredRobotServingEngine(engine)

    d0 = router.route(
        RobotServingQuery(
            query_id="q0",
            prompt_ids=[1, 2, 3],
            sensor_features=[4.2] + [0.0] * 15,
            difficulty_budget_flops=1e6,
            requires_symbolic_synthesis=False,
            ground_truth_action="NOMINAL_HOLD",
        )
    )
    assert d0.selected_tier == 0
    assert d0.gpu_tokens_generated == 0
    assert d0.latency_ms < 1.0
    assert d0.formal_verified is True

    d1 = router.route(
        RobotServingQuery(
            query_id="q1",
            prompt_ids=[5, 6, 7, 8, 9],
            sensor_features=[0.1] * 16,
            difficulty_budget_flops=2e11,
            requires_symbolic_synthesis=True,
            ground_truth_action="THERMAL_THROTTLE",
            tier1_candidate="THERMAL_THROTTLE",
            tier1_uncertainty_override=0.18,
        )
    )
    assert d1.selected_tier == 1
    assert d1.formal_verified is True
    assert d1.prefix_state_reused is False

    d2 = router.route(
        RobotServingQuery(
            query_id="q2",
            prompt_ids=[10, 11, 12, 13, 14, 15],
            sensor_features=[0.3] * 16,
            difficulty_budget_flops=5e12,
            requires_symbolic_synthesis=True,
            ground_truth_action="SOLVED_DAG",
            tier1_candidate="WRONG_DRAFT",
            tier2_candidate="SOLVED_DAG",
            tier1_uncertainty_override=0.20,
        )
    )
    assert d2.selected_tier == 2
    assert d2.formal_verified is True
    assert d2.prefix_state_reused is True
    assert d2.reprefill_tokens == 0


def test_compute_aware_rlvr_anti_reward_hacking_and_gdpo_channels() -> None:
    # Adversarial 0-FLOP wrong answer on Tier 0 MUST get 0.0 across scalar and all GDPO channels
    hack = compute_aware_rlvr_reward(
        formal_verified=False,
        active_flops=0.0,
        difficulty_budget_flops=1.0e14,
        selected_tier=0,
    )
    assert hack.value == 0.0
    assert hack.components["reward/r_correctness"] == 0.0
    assert hack.components["reward/r_compute_flops"] == 0.0
    assert hack.components["reward/r_tier_economy"] == 0.0

    # Dead group (all unverified) produces strictly zero GDPO advantage
    dead_adv, _ = compute_aware_gdpo_advantages([hack, hack, hack, hack], torch.zeros(4, dtype=torch.long))
    assert float(dead_adv.abs().max().item()) == 0.0

    # Among verified solutions, lower active FLOPs and optimal tier earn higher reward
    fast_ok = compute_aware_rlvr_reward(
        formal_verified=True,
        active_flops=5.0e10,
        difficulty_budget_flops=2.0e11,
        selected_tier=1,
    )
    wasteful_ok = compute_aware_rlvr_reward(
        formal_verified=True,
        active_flops=8.0e12,
        difficulty_budget_flops=2.0e11,
        selected_tier=2,
    )
    assert fast_ok.value > wasteful_ok.value

    mixed_adv, _ = compute_aware_gdpo_advantages(
        [hack, wasteful_ok, fast_ok],
        torch.zeros(3, dtype=torch.long),
    )
    assert mixed_adv[2] > mixed_adv[1] > mixed_adv[0]


def test_cispo_preserves_rare_pivot_token_gradients_unlike_ppo_clip() -> None:
    # Token 0 ("Wait" pivot): logp jumped from -5.0 to -3.2 -> ratio = exp(1.8) = 6.05 > 1 + 0.28
    # Token 1 ("Rollback" pivot, A < 0): logp dropped from -2.0 to -4.0 -> ratio = exp(-2.0) = 0.135 < 1 - 0.20
    old_lp = torch.tensor([[-5.0, -2.0]], dtype=torch.float32)
    adv = torch.tensor([[1.5, -1.2]], dtype=torch.float32)
    mask = torch.ones_like(old_lp)

    lp_ppo = torch.tensor([[-3.2, -4.0]], dtype=torch.float32, requires_grad=True)
    loss_ppo = ppo_clipped_policy_loss(lp_ppo, old_lp, adv, eps_low=0.20, eps_high=0.28, mask=mask)
    loss_ppo.backward()
    assert lp_ppo.grad is not None
    # Standard PPO/GRPO clipping completely kills gradient flow on both rare pivot tokens!
    assert torch.allclose(lp_ppo.grad, torch.zeros_like(lp_ppo.grad), atol=1e-7)

    lp_cispo = torch.tensor([[-3.2, -4.0]], dtype=torch.float32, requires_grad=True)
    out = cispo_policy_loss(
        lp_cispo,
        old_lp,
        adv,
        eps_low=0.20,
        eps_high=0.28,
        mask=mask,
        return_diagnostics=True,
    )
    assert isinstance(out, tuple)
    loss_cispo, diag = out
    loss_cispo.backward()
    assert lp_cispo.grad is not None
    # CISPO preserves exact bounded non-zero gradients: -(1.28 * 1.5)/2 and -(0.80 * -1.2)/2
    expected_grad = torch.tensor([[-(1.28 * 1.5) / 2.0, -(0.80 * -1.2) / 2.0]])
    assert torch.allclose(lp_cispo.grad, expected_grad, atol=1e-5)
    assert diag["ppo_would_zero_grad_frac"] == pytest.approx(1.0)
    assert diag["cispo_active_grad_frac"] == pytest.approx(1.0)


def test_multiturn_try_again_anti_collapse_reward_invariants() -> None:
    ok_t1 = TurnVerificationOutcome(1, True, 0, None, (0, 0, 0, 0), "OK", "VERIFIED_PASS", "ok")
    fail_t1_v4 = TurnVerificationOutcome(1, False, 4, 0, (1, 1, 1, 1), "E1", "sig_a", "bad")
    ok_t2 = TurnVerificationOutcome(2, True, 0, None, (0, 0, 0, 0), "OK", "VERIFIED_PASS", "ok")
    repeat_t2 = TurnVerificationOutcome(2, False, 4, 0, (1, 1, 1, 1), "E1", "sig_a", "bad")
    novel_t2 = TurnVerificationOutcome(2, False, 3, 1, (0, 1, 1, 1), "E2", "sig_b", "progress")

    r_direct = compute_multiturn_try_again_reward([ok_t1])
    r_sandbag = compute_multiturn_try_again_reward([fail_t1_v4, ok_t2], ref_turn1_passed=False)
    r_sandbag_anchored = compute_multiturn_try_again_reward([fail_t1_v4, ok_t2], ref_turn1_passed=True)
    r_repeat = compute_multiturn_try_again_reward([fail_t1_v4, repeat_t2])
    r_progress = compute_multiturn_try_again_reward([fail_t1_v4, novel_t2])

    # Anti-sandbagging dominance: Turn-1 solve strictly beats deliberate Turn-1 failure + Turn-2 repair
    assert r_direct.total_reward == pytest.approx(1.0)
    assert r_direct.total_reward > r_sandbag.total_reward
    assert r_sandbag_anchored.total_reward < r_sandbag.total_reward
    assert r_sandbag_anchored.turn1_anchor_penalty > 0.0

    # Tabu repeated-error penalty + violation-reduction shaping
    assert r_repeat.repeated_error_count == 1
    assert r_repeat.tabu_repeat_penalty > 0.0
    assert r_progress.total_reward > r_repeat.total_reward


def test_prefix_rollback_decoder_and_cispo_multiturn_gain(tmp_path: Path) -> None:
    train_tasks = build_scientific_try_again_suite(n_per_domain=16, split="train", seed=123, prompt_token_len=128)
    test_tasks = build_scientific_try_again_suite(n_per_domain=12, split="test", seed=123, prompt_token_len=128)

    # Verify gold steps always pass formal verifier across all 4 domains
    for t in test_tasks[:8]:
        assert verify_scientific_hypothesis(t, t.gold_steps).passed is True

    policy = CoScientistMultiTurnPolicy()
    trainer = MultiTurnSelfCorrectionTrainer(policy, device="cpu", group_rollouts=6)
    trainer.pretrain_noisy_turn1_sft(train_tasks, steps=80, seed=7)
    trainer.train_multiturn_rl(train_tasks, loss_mode="cispo", rl_epochs=18, inner_updates_per_rollout=4, seed=9)

    harness = CoScientistTryAgainHarness(max_turns=5)
    ev = harness.evaluate_policy(policy, test_tasks, device=torch.device("cpu"))
    assert ev["try_again_at_5"] > ev["pass_at_1"]
    assert ev["relative_gain_try5_over_pass1_pct"] >= 50.0

    engine = Hybrid1MSingleGPUEngine(Hybrid1MArchConfig.compact_runtime(num_layers=4, hidden_size=64))
    decoder = PrefixRollbackTryAgainDecoder(engine, policy, tokens_per_step=4, max_attempts=5)
    # Pick a task where Turn-1 greedy misses at least 1 step so rollback triggers
    hard_task = next(
        t for t in test_tasks
        if not verify_scientific_hypothesis(
            t,
            policy.forward_turn(policy.build_turn_input([t], [None], [None], device=torch.device("cpu")))[2][0].tolist(),
        ).passed
    )
    rb_res = decoder.decode_with_prefix_rollback(hard_task)
    nv_res = decoder.decode_naive_full_reprefill(hard_task)
    assert rb_res.reprefill_tokens == 0
    assert nv_res.reprefill_tokens > 0
    assert rb_res.engine_tokens_processed < nv_res.engine_tokens_processed
    assert rb_res.repeated_error_signatures == 0

    # CLI smoke checks
    s_json = tmp_path / "serving.json"
    t_json = tmp_path / "tryagain.json"
    assert serving_cli_main(["--seq-len", "4096", "--device", "cpu", "--json-out", str(s_json)]) == 0
    assert try_again_cli_main(["--n-per-domain", "8", "--rl-epochs", "8", "--device", "cpu", "--json-out", str(t_json)]) == 0
    assert json.loads(s_json.read_text(encoding="utf-8"))["analytical_qwen4_35b_a3b_1m"]["seq_len"] == 4096
    assert "post_rl_test_eval" in json.loads(t_json.read_text(encoding="utf-8"))
