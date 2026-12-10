# CALiSol LCB surrogate vs held-out oracle (#80, steps 1-2, CPU)

Ensemble: 5 GBMs on train DOIs. Oracle: 1 GBM on val DOIs. Test: 1898 records from 7 DOIs.

## Step 1: Spearman with measured log k on test DOIs, by distance to the nearest train record

| bin | range | n | DOIs | ensemble mean | oracle |
|---|---|---:|---:|---:|---:|
| near | [0.0, 0.1) | 334 | 3 | 0.9304 | 0.9004 |
| mid | [0.1, 0.4) | 416 | 6 | 0.8540 | 0.7808 |
| far | [0.4, 0.7) | 892 | 6 | 0.7699 | 0.7631 |
| very_far | [0.7, inf) | 256 | 5 | 0.7759 | 0.7258 |
| all | | 1898 | 7 | 0.8212 | 0.7780 |

Far from train (far + very_far, n=1148): oracle Spearman 0.7065, ensemble 0.7587.

## Step 2: top designs from 2000 candidates over 8 test design tasks

| arm | n | oracle k (mS/cm) | oracle k / task k_max | calisol_design reward | dist. to nearest train | absent from atlas |
|---|---:|---:|---:|---:|---:|---:|
| lcb_k0 | 100 | 6.2025 | 0.6444 | 0.0856 | 0.2631 | 0.7800 |
| lcb_k0_top1 | 8 | 6.2221 | 0.6713 | 0.0889 | 0.6122 | 0.8750 |
| lcb_k0.5 | 100 | 6.2872 | 0.6556 | 0.0893 | 0.2240 | 0.7900 |
| lcb_k0.5_top1 | 8 | 6.2260 | 0.6674 | 0.0917 | 0.3343 | 0.5000 |
| lcb_k1 | 100 | 6.2660 | 0.6527 | 0.0873 | 0.1973 | 0.7900 |
| lcb_k1_top1 | 8 | 6.3499 | 0.6812 | 0.0710 | 0.3051 | 0.5000 |
| lcb_k2 | 100 | 6.2356 | 0.6501 | 0.0855 | 0.1906 | 0.8000 |
| lcb_k2_top1 | 8 | 6.7468 | 0.6983 | 0.0691 | 0.2186 | 0.7500 |
| best_constant_train | 8 | 6.2920 | 0.6568 | 0.0699 | 0.0006 | 0.2500 |
| nearest_train_record | 8 | 7.4777 | 0.7566 | 0.0860 | 0.0094 | 0.0000 |
| random_candidate | 8 | 4.3671 | 0.4272 | 0.0980 | 0.1990 | 0.8750 |

Committed references on the same test tasks: best_constant_train 0.0699, nearest_train_record 0.086, GDPO 0.086 (results/posttrain/README.md).

## Criteria

```json
{
  "oracle_far_from_train_spearman": 0.7065,
  "oracle_far_spearman_ge_0_5": true,
  "kill_oracle_far_spearman_lt_0_3": false,
  "lcb_k_ge_1_beats_nearest_on_oracle_with_30pct_novel": {
    "lcb_k1": false,
    "lcb_k1_top1": false,
    "lcb_k2": false,
    "lcb_k2_top1": false
  },
  "note": "The GDPO-with-LCB arm (3 seeds, Qwen3-1.7B) is not run here; it needs a GPU node."
}
```
