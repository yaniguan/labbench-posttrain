# Scaled BioWorldJEPA v2 Real-Data Post-Training & Active Decision Benchmark

- **Device**: `cpu` (`PyTorch 2.15.0+cpu`, `Python 3.11.15`)
- **Seeds**: CALiSol-23 `[0, 1, 2]` | Robot Frames `[0, 1]`

## Experiment A: Real `CALiSol-23` (13,228 Clean Rows, Zero DOI Leakage) Active Experiment Selection

- Train: `9526` rows (`15` DOIs) | Val (conformal calib): `1804` rows (`5` DOIs) | Test (unseen): `1898` rows (`7` DOIs)
- Oracle Top-48 Mean Conductivity: `15.3052 mS/cm`

### World-Model Prediction & Calibration on Unseen DOIs (`mean +/- std`)

| Metric | Value |
|---|---:|
| Ridge Baseline Spearman (all test) | `0.7332 +/- 0.0000` |
| Scaled BioWorld Ensemble Spearman (all test) | `0.7928 +/- 0.0048` |
| BioWorld Spearman Near (`d < 0.4`) | `0.8711 +/- 0.0011` |
| BioWorld Spearman Far OOD (`d >= 0.4`) | `0.7087 +/- 0.0086` |
| Ablation No-Rank Ensemble Spearman | `0.7916 +/- 0.0069` |
| Split-Conformal 90% Coverage (unseen DOIs) | `0.7044 +/- 0.0149` |
| Selective Risk-Coverage AURC (Full / No-Rank) | `0.3259` / `0.3826` |
| Total Ensemble Params (5 members) | `247690` |

### 6-Round Closed-Loop Batch Acquisition (`6 x 8 = 48` Wet-Lab Queries on Unseen DOIs)

| Strategy | Mean Measured `k` (mS/cm) | Max `k` (mS/cm) | Top-10% Hit Rate | Simple Regret (mS/cm) | Mean Dist to Train |
|---|---:|---:|---:|---:|---:|
| `random_acquisition` | `5.3116 +/- 0.4766` | `14.2705` | `0.1111` | `9.9936` | `0.4101` |
| `best_constant_train` | `11.6139 +/- 0.0000` | `17.1543` | `0.6875` | `3.6913` | `0.5886` |
| `classical_ridge_greedy` | `8.5852 +/- 0.0000` | `16.0525` | `0.3958` | `6.7200` | `0.5453` |
| `wm_greedy_point_estimate` | `11.8538 +/- 0.0045` | `16.2422` | `0.5833` | `3.4514` | `0.5611` |
| `wm_pure_uncertainty_explore` | `2.0426 +/- 1.6086` | `8.0249` | `0.0556` | `13.2626` | `0.3263` |
| `wm_static_conformal_lcb` | `12.0186 +/- 0.0264` | `16.2422` | `0.6042` | `3.2866` | `0.5564` |
| `wm_evoi_conformal` | `11.8054 +/- 0.0421` | `16.2422` | `0.5764` | `3.4998` | `0.5624` |
| `bioworld_sft_policy` | `11.6913 +/- 0.2417` | `16.2422` | `0.5833` | `3.6139` | `0.5516` |
| `bioworld_sft_mpo_gdpo_policy` | `11.7407 +/- 0.4062` | `16.2422` | `0.5972` | `3.5646` | `0.5477` |

## Experiment B: Real Embodied Robot Frames (`20,517` Frames, Episode-Disjoint Multi-Step Rollout Scaling)

### `lerobot/droid_100` (eval split: `val`, `n_windows_k20=340`)

| Horizon | Copy-State MSE | Linear Ridge MSE | Full Ensemble MSE |
|---|---:|---:|---:|
| `k1` | `0.0111` | `0.0100` | `0.0101` |
| `k5` | `0.0913` | `0.0611` | `0.0623` |
| `k10` | `0.2153` | `0.1030` | `0.1055` |
| `k20` | `0.5105` | `0.1602` | `0.1613` |

| Train Frac | Episodes | Windows | `k=1` MSE | `k=10` MSE | `k=20` MSE | `k=10` Conf-90 Cov | `k=10` AURC |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.10` | `3` | `267` | `0.0431` | `0.6315` | `0.9829` | `0.7956` | `2.0371` |
| `0.25` | `8` | `937` | `0.0168` | `0.3216` | `0.5523` | `0.8103` | `1.3527` |
| `0.50` | `17` | `2109` | `0.0111` | `0.1470` | `0.2507` | `0.8706` | `0.8430` |
| `1.00` | `34` | `4927` | `0.0100` | `0.1041` | `0.1608` | `0.6529` | `0.5764` |

### `lerobot/toto` (eval split: `test`, `n_windows_k20=359`)

| Horizon | Copy-State MSE | Linear Ridge MSE | Full Ensemble MSE |
|---|---:|---:|---:|
| `k1` | `0.0002` | `0.0001` | `0.0011` |
| `k5` | `0.0040` | `0.0036` | `0.0108` |
| `k10` | `0.0157` | `0.0137` | `0.0254` |
| `k20` | `0.0582` | `0.0502` | `0.0521` |

| Train Frac | Episodes | Windows | `k=1` MSE | `k=10` MSE | `k=20` MSE | `k=10` Conf-90 Cov | `k=10` AURC |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.10` | `3` | `421` | `0.0357` | `0.6754` | `1.6657` | `0.9164` | `1.7620` |
| `0.25` | `6` | `898` | `0.0174` | `0.3323` | `0.8037` | `0.9025` | `1.0567` |
| `0.50` | `11` | `1854` | `0.0055` | `0.1169` | `0.2881` | `0.9638` | `0.5053` |
| `1.00` | `22` | `3329` | `0.0011` | `0.0232` | `0.0443` | `1.0000` | `0.2696` |
