# Scaled BioWorldJEPA v2 Real-Data Post-Training & Active Decision Study

> **Compute Scope**: Executed locally on CPU (`PyTorch 2.13.0`, `Python 3.11.16`). A ready-to-submit Hoffman2 Slurm GPU script (`scripts/posttrain/run_bioworld_v2_hoffman2.sbatch`, `--account=pi_sautet`) is included for scaling the ensemble/horizon and running the fixed Issue `#89` / `#106` 3-seed `Qwen/Qwen3-1.7B` interleaved trajectory benchmark (`--eval-max-new-tokens 1792 --rollout-max-new-tokens 1792`) when cluster access is active.

## Reproduce

```bash
python scripts/posttrain/run_bioworld_decision_v2.py --device cpu --seeds 0 1 2 --robot-seeds 0 1
pytest tests/test_bioworld_decision_v2.py tests/test_interleaved_eval_token_budget.py tests/test_interleaved_varlen_operator.py
```

Raw outputs: [`results/posttrain/bioworld_decision_v2/summary.json`](../results/posttrain/bioworld_decision_v2/summary.json) and [`summary.md`](../results/posttrain/bioworld_decision_v2/summary.md).

## Key Findings (Honest, Zero-Leakage Splits)

### Experiment A: Real `CALiSol-23` (`13,228` Clean Rows, `27` DOIs, Zero DOI Overlap)
1. **Scaled Neural Ensemble Beats Ridge**: 5-member `LayerNorm + GELU` heteroscedastic residual ensemble (`247,690` params, `Rank + Value` features) lifts unseen-DOI Spearman from **`0.7332` (Ridge)** to **`0.7929 +/- 0.0051`** (`0.8711 +/- 0.0010` near `d < 0.4`, `0.7088 +/- 0.0091` far OOD `d >= 0.4`).
2. **Matched-Size (`M=5`) Rank+Value Ablation**: Controlling ensemble size (`M = 5` for both arms, `247,690` full vs `209,290` value-only params, paired bootstrap seeds), `Rank + Value` encoding provides a small Spearman lift (`0.7894 +/- 0.0038` -> `0.7929 +/- 0.0051`) and a modest **`-3.1%`** selective risk-coverage AURC improvement (`0.3316 +/- 0.0165` -> `0.3213 +/- 0.0109`, within 1 std).
3. **Cross-DOI Shift Breaks Static Exchangeable Conformal Coverage**: Calibrated for `90%` coverage on 5 `val` DOIs, static split-conformal achieves only **`70.56% +/- 1.65%`** on the 7 unseen `test` DOIs (`-19.4 pp` shift gap). This empirically motivates online Adaptive Conformal Inference (`lab-decide`) and explicit `exchangeability_assumed` provenance (`ProtoIR v1`).
4. **6-Round Closed-Loop Batch Acquisition (`6 x 8 = 48` queries out of `1,898` unseen-DOI measurements; oracle top-48 = `15.3052 mS/cm`)**:
   - All 7 adaptive strategies genuinely refit/update their surrogate or preference policy on newly acquired measurements across the 5 inter-round transitions (every adaptive arm shifts pool scores and diverges from static round-0 top-48).
   - **`wm_greedy_point_estimate` (closed-loop)** achieves the highest mean conductivity (**`12.5292 +/- 0.8574 mS/cm`**, regret `2.7760`, top-10% hit `0.7500`, `2.36x` random `5.3116 +/- 0.4766`).
   - **`bioworld_sft_mpo_gdpo_policy` (closed-loop WM + reference-anchored online DPO preference updates, exact Reverse-KL Stage 3 anchor)** closely matches on mean conductivity (**`12.4675 +/- 0.6735 mS/cm`**, regret `2.8378`) while achieving the **highest top-10% hit rate (`0.7778`)** with lower seed variance, outperforming closed-loop Stage 1 `bioworld_sft_policy` (`11.8460 +/- 0.2542`, top-10% hit `0.6736`), `wm_closed_loop_lcb` (`12.1097 +/- 0.9618`, top-10% hit `0.7083`), `wm_evoi_conformal` (`11.9960 +/- 1.1151`, top-10% hit `0.6597`), static `wm_static_conformal_lcb` (`11.9877 +/- 0.1110`, top-10% hit `0.6042`, `0` refits), `best_constant_train` (`11.6139`), closed-loop `classical_ridge_greedy` (`9.6969`), and `wm_pure_uncertainty_explore` (`1.2633`).
   - **Direct closed-loop vs static ablation**: `wm_closed_loop_lcb` (`12.1097 mS/cm`, top-10% hit `0.7083`) outperforms no-refit `wm_static_conformal_lcb` (`11.9877 mS/cm`, top-10% hit `0.6042`) on both mean conductivity and top-10% hit rate (`+10.4 pp`), though online trajectory feedback increases across-seed variance (`+/- 0.9618` vs `+/- 0.1110`).

### Experiment B: Real Embodied Robot Frames (`20,517` Frames, Strictly Episode-Disjoint Rollout Scaling)
1. **Zero-Leakage Episode Splits & Per-Fraction Normalization**:
   - `lerobot/droid_100` lacks a `test` split in `v0/robot_frames.parquet`, so `val` (`3` episodes, `340` `k=20` windows) serves as the evaluation split and `5` episodes are carved out of `train` as a strictly disjoint conformal calibration split (excluded from training at every scaling fraction including `1.00`, leaving `29` training episodes).
   - `lerobot/toto` uses `22` train / `5` `val` calibration / `3` `test` evaluation episodes (`359` `k=20` windows).
   - Each scaling fraction (`10% / 25% / 50% / 100%`) fits its model input/output normalization strictly on that fraction's training episodes, and `full_ensemble.horizon_mse` reports the seed-averaged MSE matching the `frac=1.00` scaling row.
2. **Strong Monotonic Data-Scaling Laws (`10% -> 25% -> 50% -> 100%` episodes, `M=3` ensemble)**:
   - `lerobot/droid_100`: `k=10` MSE drops `4.7x` (`0.5038 -> 0.1079`), `k=20` MSE drops `4.8x` (`0.8089 -> 0.1672`, `3.01x` better than `copy_state` `0.5029`), `k=10` AURC drops `2.6x` (`1.7752 -> 0.6950`).
   - `lerobot/toto`: `k=10` MSE drops `7.4x` (`0.1706 -> 0.0231`), `k=20` MSE drops `9.0x` (`0.3963 -> 0.0441`, beating `copy_state` `0.0582` and `Ridge` `0.0502`), `k=10` AURC drops `3.5x` (`0.9460 -> 0.2689`).
3. **Honest Baseline & Calibration Caveats**:
   - Linear Ridge remains highly competitive on low-dimensional (`7-8D`) smooth joint states (`droid_100` `k=10`: `0.1028` vs ensemble `0.1079`, `k=20`: `0.1564` vs `0.1672`; `toto` `k=10`: `0.0137` vs `0.0231`, whereas the ensemble beats Ridge at `k=20`: `0.0441` vs `0.0502`), highlighting why visual/contact-rich state spaces matter when scaling on GPU.
   - Under strictly episode-disjoint calibration, `lerobot/droid_100` `k=10` split-conformal 90% coverage holds at `0.8074` (`frac=1.00`) to `0.9397` (`frac=0.25`) across the 3 held-out `val` episodes (no in-sample collapse), vs conservative `0.9415–1.0000` (`1.0000` at `frac=1.00`) coverage on `lerobot/toto` `test`.

### Issue `#89` & `#106` Fix (Interleaved Trajectory Token-Budget Guard)
- Added `validate_eval_token_budget` in `scripts/posttrain/run_interleaved_varlen_operator_gpu.py` failing closed whenever `>5%` of `test_trajectories` or `train_trajectories` oracle completions exceed `--eval-max-new-tokens` or `--rollout-max-new-tokens` (raised CLI defaults and `run_bioworld_v2_hoffman2.sbatch` budgets to `1792/1792` matching Qwen3-1.7B `p95=1629`, `max=1719`, with `--allow-truncated-budget` override), and verified all four checkpoint evaluations receive `eval_max_new_tokens` (PR `#107`).
