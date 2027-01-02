"""CLI runner for scaled real-data BioWorldJEPA v2 post-training & active-decision benchmarks."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from posttrain.bioworld_decision_v2 import BioWorldV2Spec, run_bioworld_decision_v2_suite  # noqa: E402


def _render_summary_md(report: dict[str, Any]) -> str:
    ea = report["experiment_a_calisol23"]
    eb = report["experiment_b_robot_frames"]
    wm = ea["aggregated_wm_metrics"]
    acq = ea["aggregated_acquisition"]
    lines = [
        "# Scaled BioWorldJEPA v2 Real-Data Post-Training & Active Decision Benchmark",
        "",
        f"- **Device**: `{report['device']}` (`PyTorch {report['runtime']['torch']}`, `Python {report['runtime']['python']}`)",
        f"- **Seeds**: CALiSol-23 `{report['seeds_calisol']}` | Robot Frames `{report['seeds_robot']}`",
        "",
        "## Experiment A: Real `CALiSol-23` (13,228 Clean Rows, Zero DOI Leakage) Active Experiment Selection",
        "",
        f"- Train: `{ea['counts']['train_rows']}` rows (`{ea['counts']['train_dois']}` DOIs) | "
        f"Val (conformal calib): `{ea['counts']['val_rows']}` rows (`{ea['counts']['val_dois']}` DOIs) | "
        f"Test (unseen): `{ea['counts']['test_rows']}` rows (`{ea['counts']['test_dois']}` DOIs)",
        f"- Oracle Top-{report['spec']['active_rounds'] * report['spec']['active_batch_size']} Mean Conductivity: "
        f"`{ea['counts']['oracle_top_q_mean_k_mS_cm']:.4f} mS/cm`",
        "",
        "### World-Model Prediction & Calibration on Unseen DOIs (`mean +/- std`)",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Ridge Baseline Spearman (all test) | `{wm['ridge_spearman_all']['mean']:.4f} +/- {wm['ridge_spearman_all']['std']:.4f}` |",
        f"| Scaled BioWorld Ensemble Spearman (all test) | `{wm['wm_full_spearman_all']['mean']:.4f} +/- {wm['wm_full_spearman_all']['std']:.4f}` |",
        f"| BioWorld Spearman Near (`d < 0.4`) | `{wm['wm_full_spearman_near']['mean']:.4f} +/- {wm['wm_full_spearman_near']['std']:.4f}` |",
        f"| BioWorld Spearman Far OOD (`d >= 0.4`) | `{wm['wm_full_spearman_far_ood']['mean']:.4f} +/- {wm['wm_full_spearman_far_ood']['std']:.4f}` |",
        f"| Ablation No-Rank Ensemble Spearman ({int(wm['wm_norank_ensemble_size']['mean'])} members) | `{wm['wm_norank_spearman_all']['mean']:.4f} +/- {wm['wm_norank_spearman_all']['std']:.4f}` |",
        f"| Split-Conformal 90% Coverage (unseen DOIs) | `{wm['conformal_90_coverage']['mean']:.4f} +/- {wm['conformal_90_coverage']['std']:.4f}` |",
        f"| Selective Risk-Coverage AURC (Full / No-Rank, matched `M={int(wm['wm_full_ensemble_size']['mean'])}`) | `{wm['selective_aurc_full']['mean']:.4f}` / `{wm['selective_aurc_norank']['mean']:.4f}` |",
        f"| Total Ensemble Params (Full / No-Rank, `M={int(wm['wm_full_ensemble_size']['mean'])}`) | `{int(wm['total_ensemble_params']['mean'])}` / `{int(wm['norank_ensemble_params']['mean'])}` |",
        "",
        "### 6-Round Closed-Loop Batch Acquisition (`6 x 8 = 48` Wet-Lab Queries on Unseen DOIs)",
        "",
        "| Strategy | Mode | Mean Measured `k` (mS/cm) | Max `k` (mS/cm) | Top-10% Hit Rate | Simple Regret (mS/cm) | Mean Dist to Train | Mean Pool Score Shift |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for st_name, vals in acq.items():
        mode = f"closed-loop ({vals['n_surrogate_updates']} refits)" if vals["closed_loop_updates"] else "static/baseline"
        lines.append(
            f"| `{st_name}` | {mode} | `{vals['mean_measured_k_mS_cm']['mean']:.4f} +/- {vals['mean_measured_k_mS_cm']['std']:.4f}` | "
            f"`{vals['max_discovered_k_mS_cm']['mean']:.4f}` | "
            f"`{vals['top10pct_hit_rate']['mean']:.4f}` | "
            f"`{vals['simple_regret_vs_oracle_topq_mS_cm']['mean']:.4f}` | "
            f"`{vals['mean_novelty_dist_to_train']['mean']:.4f}` | "
            f"`{vals['mean_pool_score_shift']['mean']:.4f}` |"
        )

    lines += [
        "",
        "## Experiment B: Real Embodied Robot Frames (`20,517` Frames, Episode-Disjoint Multi-Step Rollout Scaling)",
        "",
    ]
    for rname, rdata in eb["robots"].items():
        lines += [
            f"### `{rname}` (eval split: `{rdata['eval_split']}`, train/cal/eval eps: `{rdata['n_train_episodes_pool']}/{rdata['n_cal_episodes']}/{rdata['n_eval_episodes']}`, `n_windows_k20={rdata['n_test_windows_k20']}`)",
            "",
            "| Horizon | Copy-State MSE | Linear Ridge MSE | Full Ensemble MSE (seed mean) |",
            "|---|---:|---:|---:|",
        ]
        for hk in ("k1", "k5", "k10", "k20"):
            lines.append(
                f"| `{hk}` | `{rdata['copy_state_mse'][hk]:.4f}` | `{rdata['linear_ridge_mse'][hk]:.4f}` | "
                f"`{rdata['full_ensemble']['horizon_mse'][hk]:.4f}` |"
            )
        lines += [
            "",
            "| Train Frac | Episodes | Windows | `k=1` MSE | `k=10` MSE | `k=20` MSE | `k=10` Conf-90 Cov | `k=10` AURC |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for pt in rdata["data_scaling_curve"]:
            lines.append(
                f"| `{pt['train_frac']:.2f}` | `{pt['n_train_episodes']}` | `{pt['n_train_windows']}` | "
                f"`{pt['k1_norm_mse_mean']:.4f}` | `{pt['k10_norm_mse_mean']:.4f}` | `{pt['k20_norm_mse_mean']:.4f}` | "
                f"`{pt['k10_conformal_90_coverage']:.4f}` | `{pt['k10_selective_aurc']:.4f}` |"
            )
        lines.append("")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run scaled real-data BioWorldJEPA v2 benchmark.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--robot-seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "posttrain" / "bioworld_decision_v2")
    ap.add_argument("--large-gpu", action="store_true", help="Use wider ensemble/epochs for Hoffman2 GPU nodes.")
    args = ap.parse_args(argv)

    spec = (
        BioWorldV2Spec(
            calisol_ensemble_size=7,
            calisol_hidden_dim=256,
            calisol_wm_epochs=80,
            sft_epochs=50,
            mpo_epochs=40,
            gdpo_steps=60,
            robot_ensemble_size=5,
            robot_hidden_dim=256,
            robot_epochs=35,
        )
        if args.large_gpu
        else BioWorldV2Spec()
    )

    report = run_bioworld_decision_v2_suite(
        seeds=tuple(args.seeds),
        robot_seeds=tuple(args.robot_seeds),
        spec=spec,
        device=args.device,
    )
    report["runtime"] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "platform": platform.system(),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_json = args.out_dir / "summary.json"
    summary_md = args.out_dir / "summary.md"
    summary_json.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    summary_md.write_text(_render_summary_md(report), encoding="utf-8")

    print(f"Wrote {summary_json} and {summary_md}")
    print(summary_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
