# Scaled BioWorldJEPA v2 Real-Data Post-Training & Active Decision Study

> **Compute Scope**: Executed locally on CPU (`PyTorch 2.15.0+cpu`, `Python 3.11.15`). A ready-to-submit Hoffman2 Slurm GPU script (`scripts/posttrain/run_bioworld_v2_hoffman2.sbatch`, `--account=pi_sautet`) is included for scaling the ensemble/horizon and running the fixed Issue `#89` 3-seed `Qwen/Qwen3-1.7B` interleaved trajectory benchmark when cluster access is active.

## Reproduce

```bash
python scripts/posttrain/run_bioworld_decision_v2.py --device cpu --seeds 0 1 2 --robot-seeds 0 1
pytest tests/test_bioworld_decision_v2.py
```

Raw outputs: [`results/posttrain/bioworld_decision_v2/summary.json`](../results/posttrain/bioworld_decision_v2/summary.json) and [`summary.md`](../results/posttrain/bioworld_decision_v2/summary.md).

## Key Findings (Honest, Zero-Leakage Splits)

### Experiment A: Real `CALiSol-23` (`13,228` Clean Rows, `27` DOIs, Zero DOI Overlap)
1. **Scaled Neural Ensemble Beats Ridge**: 5-member `LayerNorm + GELU` heteroscedastic residual ensemble (`247,690` params, `Rank + Value` features) lifts unseen-DOI Spearman from **`0.7332` (Ridge)** to **`0.7928 +/- 0.0048`** (`0.8711` near `d < 0.4`, `0.7087` far OOD `d >= 0.4`).
2. **Rank+Value Encoding Improves Uncertainty Ranking**: While overall Spearman is similar (`0.7916` no-rank vs `0.7928` full), selective risk-coverage **AURC drops `-14.8%`** (`0.3826 -> 0.3259`).
3. **Cross-DOI Shift Breaks Static Exchangeable Conformal Coverage**: Calibrated for `90%` coverage on 5 `val` DOIs, static split-conformal achieves only **`70.44% +/- 1.49%`** on the 7 unseen `test` DOIs (`-19.6 pp` shift gap). This empirically motivates online Adaptive Conformal Inference (`lab-decide`) and explicit `exchangeability_assumed` provenance (`ProtoIR v1`).
4. **6-Round Closed-Loop Discovery (`48` queries out of `1,898` unseen-DOI measurements; oracle top-48 = `15.3052 mS/cm`)**:
   - **`wm_static_conformal_lcb` (`mu - 1.0 * std`) wins**: **`12.0186 +/- 0.0264 mS/cm`** (regret `3.2866`, `2.26x` random `5.3116`, above `greedy` `11.8538`, `best_constant_train` `11.6139`, `Ridge` `8.5852`, and pure uncertainty `2.0426`).
   - Stage 2+3 post-training improves over Stage 1 SFT (`11.6913` -> `11.7407 mS/cm`, top-10% hit `0.5833 -> 0.5972`), **but** still trails direct `wm_static_conformal_lcb` (`12.0186`) on this tabular regime (honest negative result).

### Experiment B: Real Embodied Robot Frames (`20,517` Frames, Episode-Disjoint Rollout Scaling)
1. **Strong Monotonic Data-Scaling Laws (`10% -> 25% -> 50% -> 100%` episodes)**:
   - `lerobot/droid_100`: `k=10` MSE drops `6.1x` (`0.6315 -> 0.1041`), `k=20` MSE drops `6.1x` (`0.9829 -> 0.1608`, `3.17x` better than `copy_state` `0.5105`), `k=10` AURC drops `3.5x` (`2.0371 -> 0.5764`).
   - `lerobot/toto`: `k=10` MSE drops `29.1x` (`0.6754 -> 0.0232`), `k=20` MSE drops `37.6x` (`1.6657 -> 0.0443`, beating `copy_state` `0.0582` and `Ridge` `0.0502`), `k=10` AURC drops `6.5x` (`1.7620 -> 0.2696`).
2. **Honest Baseline & Calibration Caveats**:
   - Linear Ridge remains highly competitive on low-dimensional (`7-8D`) smooth joint states (`droid_100` `k=10`: `0.1030` vs ensemble `0.1055`), highlighting why visual/contact-rich state spaces matter when scaling on GPU.
   - `lerobot/droid_100` lacks a `test` split in `v0/robot_frames.parquet`, so calibration used trailing `train` frames (`val` evaluation coverage dropped to `0.6529` under episode shift at `frac=1.00`, vs `1.0000` conservative coverage on `toto` `test`).

### Issue `#89` Fix (Interleaved Trajectory Token-Budget Guard)
- Added `validate_eval_token_budget` in `scripts/posttrain/run_interleaved_varlen_operator_gpu.py` failing closed whenever `>5%` of test oracle completions exceed `--eval-max-new-tokens` (raised defaults from `416/320` to `1024/896`, with `--allow-truncated-budget` override).
