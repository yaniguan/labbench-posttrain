"""Unit & integration tests for scaled BioWorldJEPA v2 post-training and Issue #89 budget guard."""

from __future__ import annotations

import pytest
import torch

from posttrain.bioworld_decision_v2 import (
    BioWorldV2Spec,
    run_calisol_active_decision_benchmark,
    run_robot_frames_scaling_benchmark,
)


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
    )
    res = run_calisol_active_decision_benchmark(seeds=(0,), spec=fast, device="cpu")
    assert res["data_kind"] == "real_experimental_measurements_zero_doi_leakage"
    assert res["counts"]["train_dois"] > 0 and res["counts"]["test_dois"] == 7
    wm = res["aggregated_wm_metrics"]
    assert wm["wm_full_spearman_all"]["mean"] > 0.40
    assert 0.50 <= wm["conformal_90_coverage"]["mean"] <= 1.0
    acq = res["aggregated_acquisition"]
    assert acq["bioworld_sft_mpo_gdpo_policy"]["mean_measured_k_mS_cm"]["mean"] > acq["random_acquisition"]["mean_measured_k_mS_cm"]["mean"]
    assert len(res["per_seed"][0]["gdpo_telemetry"]) >= 2


def test_robot_frames_multistep_scaling_smoke() -> None:
    fast = BioWorldV2Spec(
        robot_ensemble_size=2,
        robot_hidden_dim=32,
        robot_epochs=2,
        robot_train_horizon=3,
        robot_scaling_fracs=(0.25, 1.0),
    )
    res = run_robot_frames_scaling_benchmark(seeds=(0,), spec=fast, device="cpu")
    assert "lerobot/droid_100" in res["robots"]
    assert "lerobot/toto" in res["robots"]
    for _, rdata in res["robots"].items():
        assert len(rdata["data_scaling_curve"]) == 2
        assert rdata["full_ensemble"]["horizon_mse"]["k1"] >= 0.0
        assert rdata["data_scaling_curve"][-1]["k10_conformal_90_coverage"] >= 0.50
        assert torch.isfinite(torch.tensor(rdata["data_scaling_curve"][-1]["k10_selective_aurc"]))


def test_issue89_eval_token_budget_guard() -> None:
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "posttrain" / "run_interleaved_varlen_operator_gpu.py"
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
    ok_stats = mod.validate_eval_token_budget(probs, _FakeTok(), eval_max_new_tokens=1024)
    assert ok_stats["exceed_count"] == 0 and ok_stats["p95"] == 700
