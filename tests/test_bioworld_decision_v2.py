"""Unit & integration tests for scaled BioWorldJEPA v2 post-training and Issue #89 budget guard."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pandas as pd
import pytest
import torch
import torch.nn.functional as F

import posttrain.bioworld_decision_v2 as bw2
from posttrain.bioworld_decision_v2 import (
    BioWorldV2Spec,
    _split_robot_episodes,
    run_calisol_active_decision_benchmark,
    run_robot_frames_scaling_benchmark,
)
from posttrain.kl import reverse_kl_loss_term

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_calisol_active_decision_v2_smoke_and_zero_doi_leakage() -> None:
    fast = BioWorldV2Spec(
        calisol_ensemble_size=2,
        calisol_hidden_dim=32,
        calisol_wm_epochs=3,
        sft_epochs=3,
        mpo_epochs=3,
        gdpo_steps=4,
        gdpo_group_size=4,
        active_rounds=2,
        active_batch_size=6,
        active_update_steps=3,
    )
    res = run_calisol_active_decision_benchmark(seeds=(0,), spec=fast, device="cpu")
    assert res["data_kind"] == "real_experimental_measurements_zero_doi_leakage"
    assert res["counts"]["train_dois"] > 0 and res["counts"]["test_dois"] == 7
    wm = res["aggregated_wm_metrics"]
    assert wm["wm_full_spearman_all"]["mean"] > 0.40
    assert 0.50 <= wm["conformal_90_coverage"]["mean"] <= 1.0
    assert wm["wm_full_ensemble_size"]["mean"] == float(fast.calisol_ensemble_size)
    assert wm["wm_norank_ensemble_size"]["mean"] == float(fast.calisol_ensemble_size)
    acq = res["aggregated_acquisition"]
    assert acq["bioworld_sft_mpo_gdpo_policy"]["mean_measured_k_mS_cm"]["mean"] > acq["random_acquisition"]["mean_measured_k_mS_cm"]["mean"]
    assert len(res["per_seed"][0]["gdpo_telemetry"]) >= 2


def test_calisol_norank_ablation_uses_equal_ensemble_size(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_members: list[int] = []
    orig_train = bw2._train_calisol_ensemble

    def spy_train(*args, **kwargs):
        seen_members.append(int(kwargs["n_members"]))
        return orig_train(*args, **kwargs)

    monkeypatch.setattr(bw2, "_train_calisol_ensemble", spy_train)
    fast = BioWorldV2Spec(
        calisol_ensemble_size=5,
        calisol_hidden_dim=16,
        calisol_wm_epochs=1,
        sft_epochs=1,
        mpo_epochs=1,
        gdpo_steps=2,
        gdpo_group_size=4,
        active_rounds=2,
        active_batch_size=4,
        active_update_steps=2,
    )
    res = run_calisol_active_decision_benchmark(seeds=(0,), spec=fast, device="cpu")
    assert seen_members == [5, 5], f"Expected matched M=5 for full and no-rank ablation, got {seen_members}"
    wm0 = res["per_seed"][0]["wm_metrics"]
    assert wm0["wm_full_ensemble_size"] == 5
    assert wm0["wm_norank_ensemble_size"] == 5


def test_calisol_closed_loop_acquisition_updates_between_rounds() -> None:
    fast = BioWorldV2Spec(
        calisol_ensemble_size=2,
        calisol_hidden_dim=24,
        calisol_wm_epochs=2,
        sft_epochs=2,
        mpo_epochs=2,
        gdpo_steps=2,
        gdpo_group_size=4,
        active_rounds=3,
        active_batch_size=6,
        active_update_steps=5,
    )
    res = run_calisol_active_decision_benchmark(seeds=(0,), spec=fast, device="cpu")
    acq = res["per_seed"][0]["acquisition_strategies"]

    # Static LCB baseline must perform 0 updates and match round-0 static top-Q
    static_lcb = acq["wm_static_conformal_lcb"]
    assert static_lcb["closed_loop_updates"] is False
    assert static_lcb["n_surrogate_updates"] == 0
    assert static_lcb["mean_pool_score_shift"] == 0.0
    assert static_lcb["differs_from_static_topq"] is False

    # Every closed-loop strategy must genuinely refit between rounds and shift pool scores
    adaptive_names = (
        "classical_ridge_greedy",
        "wm_greedy_point_estimate",
        "wm_pure_uncertainty_explore",
        "wm_closed_loop_lcb",
        "wm_evoi_conformal",
        "bioworld_sft_policy",
        "bioworld_sft_mpo_gdpo_policy",
    )
    for name in adaptive_names:
        st = acq[name]
        assert st["closed_loop_updates"] is True, name
        assert st["n_surrogate_updates"] == fast.active_rounds - 1, name
        assert st["mean_pool_score_shift"] > 0.0, f"{name} did not update pool scores between rounds"
        assert len(st["round_batch_mean_k_curve"]) == fast.active_rounds

    assert any(acq[name]["differs_from_static_topq"] for name in adaptive_names)


def test_robot_frames_multistep_scaling_smoke_and_disjoint_droid_calibration() -> None:
    df_all = pd.read_parquet(REPO_ROOT / "data" / "v0" / "robot_frames.parquet")
    for repo in ("lerobot/droid_100", "lerobot/toto"):
        tr_df, cal_df, te_df, eval_split = _split_robot_episodes(df_all[df_all["repo"] == repo])
        tr_eps = set(tr_df["episode"].unique().tolist())
        cal_eps = set(cal_df["episode"].unique().tolist())
        te_eps = set(te_df["episode"].unique().tolist())
        assert tr_eps and cal_eps and te_eps
        assert tr_eps.isdisjoint(cal_eps), f"{repo} calibration leaked into train"
        assert tr_eps.isdisjoint(te_eps), f"{repo} eval leaked into train"
        assert cal_eps.isdisjoint(te_eps), f"{repo} calibration leaked into eval"
        if repo == "lerobot/droid_100":
            assert eval_split == "val"
            assert len(cal_eps) >= 3

    fast = BioWorldV2Spec(
        robot_ensemble_size=2,
        robot_hidden_dim=32,
        robot_epochs=2,
        robot_train_horizon=3,
        robot_scaling_fracs=(0.25, 1.0),
    )
    res = run_robot_frames_scaling_benchmark(seeds=(0, 1), spec=fast, device="cpu")
    assert "lerobot/droid_100" in res["robots"]
    assert "lerobot/toto" in res["robots"]
    for repo, rdata in res["robots"].items():
        assert len(rdata["data_scaling_curve"]) == 2
        assert rdata["episode_overlap_counts"] == {"train_cal": 0, "train_eval": 0, "cal_eval": 0}
        assert set(rdata["train_episodes"]).isdisjoint(set(rdata["cal_episodes"]))
        assert set(rdata["train_episodes"]).isdisjoint(set(rdata["eval_episodes"]))
        assert set(rdata["cal_episodes"]).isdisjoint(set(rdata["eval_episodes"]))
        # Even at frac=1.00, training episodes must exclude carved calibration episodes
        assert rdata["data_scaling_curve"][-1]["n_train_episodes"] == rdata["n_train_episodes_pool"]
        # Seed-averaged full_ensemble horizon MSE must match the frac=1.00 scaling curve row
        last_pt = rdata["data_scaling_curve"][-1]
        assert rdata["full_ensemble"]["horizon_mse"]["k1"] == last_pt["k1_norm_mse_mean"]
        assert rdata["full_ensemble"]["horizon_mse"]["k10"] == last_pt["k10_norm_mse_mean"]
        assert rdata["full_ensemble"]["horizon_mse"]["k20"] == last_pt["k20_norm_mse_mean"]
        assert rdata["full_ensemble"]["horizon_mse"]["k1"] >= 0.0
        assert last_pt["k10_conformal_90_coverage"] >= 0.50
        assert torch.isfinite(torch.tensor(last_pt["k10_selective_aurc"]))


def test_gdpo_stage3_kl_gradient_matches_exact_reverse_kl() -> None:
    torch.manual_seed(7)
    logits_a = torch.randn(4, 8, requires_grad=True)
    logits_b = logits_a.detach().clone().requires_grad_(True)
    ref_logits = torch.randn(4, 8)
    logp_ref = F.log_softmax(ref_logits, dim=1)

    logp_a = F.log_softmax(logits_a, dim=1)
    probs_a = logp_a.exp()
    kl_surrogate = (
        probs_a.detach()
        * reverse_kl_loss_term(
            logp_a,
            logp_ref,
            estimator="k3",
            input_clamp_value=None,
            output_clamp_value=None,
        )
    ).sum(dim=1).mean()
    kl_surrogate.backward()

    logp_b = F.log_softmax(logits_b, dim=1)
    probs_b = logp_b.exp()
    kl_exact = (probs_b * (logp_b - logp_ref)).sum(dim=1).mean()
    kl_exact.backward()

    assert torch.allclose(kl_surrogate.detach(), kl_exact.detach(), atol=1e-6)
    assert logits_a.grad is not None and logits_b.grad is not None
    assert torch.allclose(logits_a.grad, logits_b.grad, atol=1e-6)


def test_hoffman2_sbatch_token_budgets_meet_qwen3_requirement() -> None:
    sbatch = (REPO_ROOT / "scripts" / "posttrain" / "run_bioworld_v2_hoffman2.sbatch").read_text(encoding="utf-8")
    eval_m = re.search(r"--eval-max-new-tokens\s+(\d+)", sbatch)
    rollout_m = re.search(r"--rollout-max-new-tokens\s+(\d+)", sbatch)
    assert eval_m is not None, "Missing --eval-max-new-tokens in Hoffman2 sbatch script"
    assert rollout_m is not None, "Missing --rollout-max-new-tokens in Hoffman2 sbatch script"
    assert int(eval_m.group(1)) >= 1792
    assert int(rollout_m.group(1)) >= 1792


def test_issue89_eval_token_budget_guard() -> None:
    script = REPO_ROOT / "scripts" / "posttrain" / "run_interleaved_varlen_operator_gpu.py"
    spec = importlib.util.spec_from_file_location("interleaved_runner", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class _FakeTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return list(range(len(text.split())))

    probs = [{"completion_raw": " ".join(["tok"] * n)} for n in (100, 200, 500, 600, 700)]
    with pytest.raises(ValueError, match="truncates"):
        mod.validate_eval_token_budget(probs, _FakeTok(), eval_max_new_tokens=416)
    with pytest.raises(ValueError, match="--rollout-max-new-tokens"):
        mod.validate_eval_token_budget(
            probs,
            _FakeTok(),
            eval_max_new_tokens=416,
            budget_name="Rollout",
            flag_name="--rollout-max-new-tokens",
        )
    ok_stats = mod.validate_eval_token_budget(probs, _FakeTok(), eval_max_new_tokens=1024)
    assert ok_stats["exceed_count"] == 0 and ok_stats["p95"] == 700

    src = script.read_text(encoding="utf-8")
    eval_def = re.search(r'"--eval-max-new-tokens".*default=(\d+)', src)
    rollout_def = re.search(r'"--rollout-max-new-tokens".*default=(\d+)', src)
    assert eval_def is not None and int(eval_def.group(1)) >= 1792
    assert rollout_def is not None and int(rollout_def.group(1)) >= 1792
