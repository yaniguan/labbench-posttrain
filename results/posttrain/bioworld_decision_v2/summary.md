# Scaled BioWorldJEPA v2 Real-Data Post-Training & Active Decision Benchmark

- **Device**: `cpu` (`PyTorch 2.13.0`, `Python 3.11.16`)
- **Seeds**: CALiSol-23 `[0, 1, 2]` | Robot Frames `[0, 1]`

## Experiment A: Real `CALiSol-23` (13,228 Clean Rows, Zero DOI Leakage) Active Experiment Selection

- Train: `9526` rows (`15` DOIs) | Val (conformal calib): `1804` rows (`5` DOIs) | Test (unseen): `1898` rows (`7` DOIs)
- Oracle Top-48 Mean Conductivity: `15.3052 mS/cm`

### World-Model Prediction & Calibration on Unseen DOIs (`mean +/- std`)

| Metric | Value |
|---|---:|
| Ridge Baseline Spearman (all test) | `0.7332 +/- 0.0000` |
| Scaled BioWorld Ensemble Spearman (all test) | `0.7929 +/- 0.0051` |
| BioWorld Spearman Near (`d < 0.4`) | `0.8711 +/- 0.0010` |
| BioWorld Spearman Far OOD (`d >= 0.4`) | `0.7088 +/- 0.0091` |
| Ablation No-Rank Ensemble Spearman (5 members) | `0.7894 +/- 0.0038` |
| Split-Conformal 90% Coverage (unseen DOIs) | `0.7056 +/- 0.0165` |
| Selective Risk-Coverage AURC (Full / No-Rank, matched `M=5`) | `0.3213` / `0.3316` |
| Total Ensemble Params (Full / No-Rank, `M=5`) | `247690` / `209290` |

### 6-Round Closed-Loop Batch Acquisition (`6 x 8 = 48` Wet-Lab Queries on Unseen DOIs)

| Strategy | Mode | Mean Measured `k` (mS/cm) | Max `k` (mS/cm) | Top-10% Hit Rate | Simple Regret (mS/cm) | Mean Dist to Train | Mean Pool Score Shift |
|---|---|---:|---:|---:|---:|---:|---:|
| `random_acquisition` | static/baseline | `5.3116 +/- 0.4766` | `14.2705` | `0.1111` | `9.9936` | `0.4101` | `0.0000` |
| `best_constant_train` | static/baseline | `11.6139 +/- 0.0000` | `17.1543` | `0.6875` | `3.6913` | `0.5886` | `0.0000` |
| `classical_ridge_greedy` | closed-loop (5 refits) | `9.6969 +/- 0.0000` | `16.2422` | `0.4792` | `5.6083` | `0.5242` | `0.0087` |
| `wm_greedy_point_estimate` | closed-loop (5 refits) | `12.5292 +/- 0.8574` | `16.4348` | `0.7500` | `2.7760` | `0.7286` | `0.1161` |
| `wm_pure_uncertainty_explore` | closed-loop (5 refits) | `1.2633 +/- 0.4331` | `7.4914` | `0.0069` | `14.0419` | `0.3038` | `0.0199` |
| `wm_static_conformal_lcb` | static/baseline | `11.9877 +/- 0.1110` | `16.2422` | `0.6042` | `3.3176` | `0.5558` | `0.0000` |
| `wm_closed_loop_lcb` | closed-loop (5 refits) | `12.1097 +/- 0.9618` | `16.2422` | `0.7083` | `3.1955` | `0.4661` | `0.2694` |
| `wm_evoi_conformal` | closed-loop (5 refits) | `11.9960 +/- 1.1151` | `16.4348` | `0.6597` | `3.3092` | `0.6454` | `0.1648` |
| `bioworld_sft_policy` | closed-loop (5 refits) | `11.8460 +/- 0.2542` | `16.4348` | `0.6736` | `3.4592` | `0.7414` | `0.0916` |
| `bioworld_sft_mpo_gdpo_policy` | closed-loop (5 refits) | `12.4675 +/- 0.6735` | `16.2422` | `0.7778` | `2.8378` | `0.4761` | `0.0890` |

## Experiment B: Real Embodied Robot Frames (`20,517` Frames, Episode-Disjoint Multi-Step Rollout Scaling)

### `lerobot/droid_100` (eval split: `val`, train/cal/eval eps: `29/5/3`, `n_windows_k20=340`)

| Horizon | Copy-State MSE | Linear Ridge MSE | Full Ensemble MSE (seed mean) |
|---|---:|---:|---:|
| `k1` | `0.0111` | `0.0101` | `0.0102` |
| `k5` | `0.0909` | `0.0615` | `0.0632` |
| `k10` | `0.2129` | `0.1028` | `0.1079` |
| `k20` | `0.5029` | `0.1564` | `0.1672` |

| Train Frac | Episodes | Windows | `k=1` MSE | `k=10` MSE | `k=20` MSE | `k=10` Conf-90 Cov | `k=10` AURC |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.10` | `3` | `267` | `0.0321` | `0.5038` | `0.8089` | `0.8368` | `1.7752` |
| `0.25` | `7` | `641` | `0.0200` | `0.3047` | `0.4819` | `0.9397` | `1.2894` |
| `0.50` | `14` | `1802` | `0.0111` | `0.1449` | `0.2553` | `0.8779` | `0.8807` |
| `1.00` | `29` | `4200` | `0.0102` | `0.1079` | `0.1672` | `0.8074` | `0.6950` |

### `lerobot/toto` (eval split: `test`, train/cal/eval eps: `22/5/3`, `n_windows_k20=359`)

| Horizon | Copy-State MSE | Linear Ridge MSE | Full Ensemble MSE (seed mean) |
|---|---:|---:|---:|
| `k1` | `0.0002` | `0.0001` | `0.0011` |
| `k5` | `0.0040` | `0.0036` | `0.0104` |
| `k10` | `0.0157` | `0.0137` | `0.0231` |
| `k20` | `0.0582` | `0.0502` | `0.0441` |

| Train Frac | Episodes | Windows | `k=1` MSE | `k=10` MSE | `k=20` MSE | `k=10` Conf-90 Cov | `k=10` AURC |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.10` | `3` | `421` | `0.0045` | `0.1706` | `0.3963` | `0.9735` | `0.9460` |
| `0.25` | `6` | `898` | `0.0045` | `0.1449` | `0.3279` | `0.9805` | `0.8408` |
| `0.50` | `11` | `1854` | `0.0032` | `0.0623` | `0.1294` | `0.9415` | `0.4123` |
| `1.00` | `22` | `3329` | `0.0011` | `0.0231` | `0.0441` | `1.0000` | `0.2689` |
