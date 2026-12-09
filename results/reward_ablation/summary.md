# Reward ablation results

## S1 protocol QA (BioProBench PQA/ORD/ERR)

Held-out primary metric: `accuracy`; secondary: `parsed`. Mean ± sample std over seeds.

Base model (no training): `accuracy` = 0.2208, `parsed` = 0.7167

| Method | Training signal | accuracy | parsed | train s/step | peak mem GB |
|---|---|---:|---:|---:|---:|
| `sft` | - | 0.4930 ± 0.0264 (n=3) | 0.9709 ± 0.0072 (n=3) | 0.32 | 69.7 |
| `dpo` | verifier-ranked pairs | 0.4639 ± 0.0483 (n=3) | 0.8764 ± 0.1535 (n=3) | 0.69 | 31.1 |
| `ipo` | verifier-ranked pairs | 0.4320 ± 0.0334 (n=3) | 0.8333 ± 0.1229 (n=3) | 0.69 | 31.1 |
| `simpo` | verifier-ranked pairs | 0.4445 ± 0.0349 (n=3) | 0.8097 ± 0.1629 (n=3) | 0.68 | 31.1 |
| `orpo` | verifier-ranked pairs | 0.4708 ± 0.0150 (n=3) | 0.9736 ± 0.0105 (n=3) | 0.68 | 31.1 |
| `kto` | verifier-labelled | 0.4750 ± 0.0364 (n=3) | 0.9681 ± 0.0146 (n=3) | 0.69 | 31.1 |
| `dpo_random` | random-ranked pairs (control) | 0.4583 ± 0.0110 (n=3) | 0.9375 ± 0.0144 (n=3) | 0.68 | 31.1 |
| `grpo_true` | patched verifier | 0.5167 ± 0.0150 (n=3) | 0.9806 ± 0.0024 (n=3) | 10.21 | 69.3 |
| `grpo_format` | format-only (control) | 0.4917 ± 0.0167 (n=3) | 0.9819 ± 0.0064 (n=3) | 8.86 | 68.9 |
| `grpo_random` | random (control) | 0.4847 ± 0.0292 (n=3) | 0.9639 ± 0.0064 (n=3) | 10.64 | 69.4 |
| `gdpo_true` | patched verifier, gated channels | 0.5070 ± 0.0134 (n=3) | 0.9819 ± 0.0024 (n=3) | 10.33 | 69.3 |
| `cispo_true` | patched verifier | 0.5097 ± 0.0168 (n=3) | 0.9833 ± 0.0042 (n=3) | 10.24 | 69.3 |
| `ppo_true` | patched verifier | 0.5125 ± 0.0059 (n=2) | 0.9583 ± 0.0354 (n=2) | 3.09 | 68.4 |
| `ppo_rm` | learned BT reward model | 0.5041 ± 0.0059 (n=2) | 0.9605 ± 0.0088 (n=2) | 4.42 | 69.4 |

**Go/no-go (true vs format-only, > 2σ on held-out primary):**

- `grpo_true`: delta_vs_format=0.025, two_sigma=0.0449, delta_vs_random=0.0319, verdict=NO-GO
- `gdpo_true`: delta_vs_format=0.0153, two_sigma=0.0427, delta_vs_random=0.0222, verdict=NO-GO
- `cispo_true`: delta_vs_format=0.0181, two_sigma=0.0473, delta_vs_random=0.025, verdict=NO-GO
- `ppo_true`: delta_vs_format=0.0208, two_sigma=0.0354, delta_vs_random=0.0278, verdict=NO-GO
- `ppo_rm`: delta_vs_format=0.0125, two_sigma=0.0353, delta_vs_random=0.0194, verdict=NO-GO
- `dpo`: delta_vs_format=-0.0278, two_sigma=0.1022, delta_vs_random=-0.0209, verdict=NO-GO

Bradley-Terry reward model (held-out): pairwise accuracy 0.6972 ± 0.1132 (n=3); Spearman vs verifier 0.3685 ± 0.0497 (n=3).
PPO with the learned RM, last-5-step train means: proxy 1.7557 ± 1.6971 (n=2), verifier gold 0.5965 ± 0.0383 (n=2).

Profiling (per job, mean over seeds):

| Job | wall s | GPU util % | max GPU mem MiB | GPUs |
|---|---:|---:|---:|---|
| core_profile | 1133 | 77.3 | 75790 | NVIDIA RTX PRO 6000 Blackwell Server Edition |
| rl_cispo_true_profile | 471 | 78.7 | 75472 | NVIDIA RTX PRO 6000 Blackwell Server Edition |
| rl_gdpo_true_profile | 475 | 78.4 | 75012 | NVIDIA RTX PRO 6000 Blackwell Server Edition |
| rl_grpo_format_profile | 417 | 76.7 | 74552 | NVIDIA RTX PRO 6000 Blackwell Server Edition |
| rl_grpo_random_profile | 488 | 78.6 | 74198 | NVIDIA RTX PRO 6000 Blackwell Server Edition |
| rl_grpo_true_profile | 471 | 79.1 | 75105 | NVIDIA RTX PRO 6000 Blackwell Server Edition |
| rl_ppo_rm_profile | 273 | 44.1 | 74754 | NVIDIA RTX PRO 6000 Blackwell Server Edition |
| rl_ppo_true_profile | 181 | 55.7 | 73944 | NVIDIA RTX PRO 6000 Blackwell Server Edition |

## S2 NL -> typed IR (protocol2actions)

Held-out primary metric: `exact_step_rate`; secondary: `v3_total`. Mean ± sample std over seeds.

Base model (no training): `exact_step_rate` = 0.0, `v3_total` = 0.0

| Method | Training signal | exact_step_rate | v3_total | train s/step | peak mem GB |
|---|---|---:|---:|---:|---:|
| `sft` | - | 0.9714 ± 0.0000 (n=3) | 0.9976 ± 0.0006 (n=3) | 0.41 | 58.2 |
| `dpo` | verifier-ranked pairs | 0.5592 ± 0.1895 (n=3) | 0.6007 ± 0.3578 (n=3) | 0.78 | 24.4 |
| `ipo` | verifier-ranked pairs | 0.0633 ± 0.1097 (n=3) | 0.0658 ± 0.1140 (n=3) | 0.78 | 24.1 |
| `simpo` | verifier-ranked pairs | 0.3387 ± 0.1519 (n=3) | 0.3493 ± 0.1525 (n=3) | 0.78 | 24.1 |
| `orpo` | verifier-ranked pairs | 0.8661 ± 0.0912 (n=3) | 0.9613 ± 0.0312 (n=3) | 0.78 | 24.5 |
| `kto` | verifier-labelled | 0.8652 ± 0.0920 (n=3) | 0.9588 ± 0.0335 (n=3) | 0.78 | 24.1 |
| `dpo_random` | random-ranked pairs (control) | 0.6564 ± 0.1531 (n=3) | 0.5243 ± 0.1339 (n=3) | 0.78 | 24.9 |
| `grpo_true` | patched verifier | 0.9353 ± 0.0625 (n=3) | 0.9854 ± 0.0212 (n=3) | 27.14 | 29.7 |
| `grpo_format` | format-only (control) | 0.9714 ± 0.0000 (n=3) | 0.9977 ± 0.0006 (n=3) | 29.54 | 29.7 |
| `grpo_random` | random (control) | 0.9714 ± 0.0000 (n=3) | 0.9976 ± 0.0006 (n=3) | 40.28 | 30.8 |
| `gdpo_true` | patched verifier, gated channels | 0.9714 ± 0.0000 (n=3) | 0.9974 ± 0.0002 (n=3) | 39.28 | 30.4 |
| `cispo_true` | patched verifier | 0.9714 ± 0.0000 (n=3) | 0.9978 ± 0.0005 (n=3) | 27.22 | 30.7 |
| `ppo_true` | patched verifier | 0.9018 ± 0.0025 (n=2) | 0.9231 ± 0.0132 (n=2) | 15.17 | 58.1 |
| `ppo_rm` | learned BT reward model | 0.9472 ± 0.0343 (n=2) | 0.9651 ± 0.0456 (n=2) | 19.89 | 61.4 |

**Go/no-go (true vs format-only, > 2σ on held-out primary):**

- `grpo_true`: delta_vs_format=-0.0361, two_sigma=0.1251, delta_vs_random=-0.0361, verdict=NO-GO
- `gdpo_true`: delta_vs_format=0.0, two_sigma=0.0, delta_vs_random=0.0, verdict=NO-GO
- `cispo_true`: delta_vs_format=0.0, two_sigma=0.0, delta_vs_random=0.0, verdict=NO-GO
- `ppo_true`: delta_vs_format=-0.0696, two_sigma=0.0051, delta_vs_random=-0.0696, verdict=NO-GO
- `ppo_rm`: delta_vs_format=-0.0242, two_sigma=0.0686, delta_vs_random=-0.0242, verdict=NO-GO
- `dpo`: delta_vs_format=-0.4122, two_sigma=0.3791, delta_vs_random=-0.4122, verdict=NO-GO

Bradley-Terry reward model (held-out): pairwise accuracy 0.9444 ± 0.0962 (n=3); Spearman vs verifier 0.3386 ± 0.1007 (n=3).
PPO with the learned RM, last-5-step train means: proxy 6.2774 ± 0.5784 (n=2), verifier gold 0.6799 ± 0.0986 (n=2).

Profiling (per job, mean over seeds):

| Job | wall s | GPU util % | max GPU mem MiB | GPUs |
|---|---:|---:|---:|---|
| core_profile | 1430 | 83.7 | 63498 | NVIDIA RTX PRO 6000 Blackwell Server Edition |
| rl_cispo_true_profile | 1166 | 75.7 | 36385 | NVIDIA RTX PRO 6000 Blackwell Server Edition |
| rl_gdpo_true_profile | 1669 | 58.0 | 36074 | NVIDIA RTX PRO 6000 Blackwell Server Edition |
| rl_grpo_format_profile | 1271 | 66.1 | 35278 | NVIDIA RTX PRO 6000 Blackwell Server Edition |
| rl_grpo_random_profile | 1713 | 56.4 | 36386 | NVIDIA RTX PRO 6000 Blackwell Server Edition |
| rl_grpo_true_profile | 1161 | 75.9 | 35220 | NVIDIA RTX PRO 6000 Blackwell Server Edition |
| rl_ppo_rm_profile | 909 | 34.4 | 67062 | NVIDIA RTX PRO 6000 Blackwell Server Edition |
| rl_ppo_true_profile | 691 | 45.4 | 63405 | NVIDIA RTX PRO 6000 Blackwell Server Edition |

## S3 scheduling (priority list, server-side decode)

Held-out primary metric: `feasible`; secondary: `gap_pct_feasible`. Mean ± sample std over seeds.

Base model (no training): `feasible` = 0.0, `gap_pct_feasible` = None

| Method | Training signal | feasible | gap_pct_feasible | train s/step | peak mem GB |
|---|---|---:|---:|---:|---:|
| `sft` | - | 0.9375 ± 0.0273 (n=3) | 13.0287 ± 0.4160 (n=3) | 0.52 | 39.0 |
| `dpo` | verifier-ranked pairs | 0.5062 ± 0.1089 (n=3) | 12.2285 ± 1.9949 (n=3) | 1.04 | 20.8 |
| `ipo` | verifier-ranked pairs | 0.1833 ± 0.3068 (n=3) | 11.7157 ± 0.8197 (n=2) | 1.04 | 20.8 |
| `simpo` | verifier-ranked pairs | 0.4479 ± 0.2103 (n=3) | 13.0318 ± 1.3440 (n=3) | 1.04 | 20.8 |
| `orpo` | verifier-ranked pairs | 0.9313 ± 0.0287 (n=3) | 12.8573 ± 0.2018 (n=3) | 1.04 | 20.8 |
| `kto` | verifier-labelled | 0.9146 ± 0.0282 (n=3) | 12.9344 ± 0.3295 (n=3) | 1.04 | 20.8 |
| `dpo_random` | random-ranked pairs (control) | 0.7834 ± 0.0816 (n=3) | 13.0900 ± 0.4764 (n=3) | 1.04 | 20.8 |
| `grpo_true` | patched verifier | 0.9563 ± 0.0188 (n=3) | 12.7042 ± 0.3618 (n=3) | 22.02 | 26.4 |
| `grpo_format` | format-only (control) | 0.9563 ± 0.0063 (n=3) | 13.0750 ± 0.3638 (n=3) | 26.78 | 26.3 |
| `grpo_random` | random (control) | 0.9083 ± 0.0130 (n=3) | 12.9005 ± 0.1918 (n=3) | 35.32 | 26.4 |
| `gdpo_true` | patched verifier, gated channels | 0.9458 ± 0.0157 (n=3) | 12.7340 ± 0.3345 (n=3) | 24.66 | 26.4 |
| `cispo_true` | patched verifier | 0.9417 ± 0.0095 (n=3) | 12.5366 ± 0.3769 (n=3) | 26.59 | 26.4 |
| `ppo_true` | patched verifier | pending | pending | - | - |
| `ppo_rm` | learned BT reward model | 0.4625 ± 0.6541 (n=2) | 12.3939 ± 0.0000 (n=1) | 11.69 | 53.3 |

**Go/no-go (true vs format-only, > 2σ on held-out primary):**

- `grpo_true`: delta_vs_format=0.0, two_sigma=0.0395, delta_vs_random=0.0479, verdict=NO-GO
- `gdpo_true`: delta_vs_format=-0.0104, two_sigma=0.0338, delta_vs_random=0.0375, verdict=NO-GO
- `cispo_true`: delta_vs_format=-0.0146, two_sigma=0.0228, delta_vs_random=0.0333, verdict=NO-GO
- `ppo_true`: verdict=pending
- `ppo_rm`: delta_vs_format=-0.4938, two_sigma=1.3082, delta_vs_random=-0.4458, verdict=NO-GO
- `dpo`: delta_vs_format=-0.45, two_sigma=0.2182, delta_vs_random=-0.4021, verdict=NO-GO

Bradley-Terry reward model (held-out): pairwise accuracy 0.6849 ± 0.0159 (n=3); Spearman vs verifier 0.1082 ± 0.0695 (n=3).
PPO with the learned RM, last-5-step train means: proxy 0.0942 ± 1.4042 (n=2), verifier gold 0.2819 ± 0.3987 (n=2).

Profiling (per job, mean over seeds):

| Job | wall s | GPU util % | max GPU mem MiB | GPUs |
|---|---:|---:|---:|---|
| core_profile | 1466 | 91.3 | 45226 | NVIDIA RTX PRO 6000 Blackwell Server Edition |
| rl_cispo_true_profile | 1152 | 59.6 | 31170 | NVIDIA L40S, NVIDIA RTX PRO 6000 Blackwell Server Edition |
| rl_gdpo_true_profile | 1072 | 58.5 | 31289 | NVIDIA RTX PRO 6000 Blackwell Server Edition |
| rl_grpo_format_profile | 1194 | 59.4 | 30999 | NVIDIA L40S |
| rl_grpo_random_profile | 1593 | 52.4 | 30994 | NVIDIA A100-SXM4-40GB, NVIDIA H100 NVL, NVIDIA L40S |
| rl_grpo_true_profile | 961 | 64.5 | 31216 | NVIDIA RTX PRO 6000 Blackwell Server Edition |
| rl_ppo_rm_profile | 558 | 37.8 | 62188 | NVIDIA RTX PRO 6000 Blackwell Server Edition |

## S4 device code (Opentrons, mock-simulated)

Held-out primary metric: `exact_primitive_seq`; secondary: `sim_ok`. Mean ± sample std over seeds.

Base model (no training): `exact_primitive_seq` = 0.0, `sim_ok` = 0.0

| Method | Training signal | exact_primitive_seq | sim_ok | train s/step | peak mem GB |
|---|---|---:|---:|---:|---:|
| `sft` | - | 1.0000 ± 0.0000 (n=3) | 1.0000 ± 0.0000 (n=3) | 0.52 | 34.4 |
| `dpo` | verifier-ranked pairs | 0.0389 ± 0.0474 (n=3) | 0.0389 ± 0.0474 (n=3) | 0.54 | 13.9 |
| `ipo` | verifier-ranked pairs | 0.0000 ± 0.0000 (n=3) | 0.0000 ± 0.0000 (n=3) | 0.53 | 13.9 |
| `simpo` | verifier-ranked pairs | 0.0000 ± 0.0000 (n=3) | 0.0000 ± 0.0000 (n=3) | 0.53 | 13.9 |
| `orpo` | verifier-ranked pairs | 0.9750 ± 0.0221 (n=3) | 0.9833 ± 0.0221 (n=3) | 0.53 | 13.9 |
| `kto` | verifier-labelled | 0.9806 ± 0.0127 (n=3) | 0.9861 ± 0.0173 (n=3) | 0.52 | 13.9 |
| `dpo_random` | random-ranked pairs (control) | 0.2833 ± 0.4907 (n=3) | 0.2861 ± 0.4955 (n=3) | 0.52 | 13.9 |
| `grpo_true` | patched verifier | 1.0000 ± 0.0000 (n=3) | 1.0000 ± 0.0000 (n=3) | 90.94 | 23.2 |
| `grpo_format` | format-only (control) | 1.0000 ± 0.0000 (n=3) | 1.0000 ± 0.0000 (n=3) | 90.85 | 18.1 |
| `grpo_random` | random (control) | 0.9972 ± 0.0048 (n=3) | 1.0000 ± 0.0000 (n=3) | 88.66 | 23.0 |
| `gdpo_true` | patched verifier, gated channels | 1.0000 ± 0.0000 (n=3) | 1.0000 ± 0.0000 (n=3) | 91.33 | 23.2 |
| `cispo_true` | patched verifier | 1.0000 ± 0.0000 (n=3) | 1.0000 ± 0.0000 (n=3) | 89.67 | 23.1 |
| `ppo_true` | patched verifier | 0.9917 ± 0.0144 (n=3) | 0.9917 ± 0.0144 (n=3) | 23.36 | 27.4 |
| `ppo_rm` | learned BT reward model | 0.9972 ± 0.0048 (n=3) | 1.0000 ± 0.0000 (n=3) | 19.64 | 29.9 |

**Go/no-go (true vs format-only, > 2σ on held-out primary):**

- `grpo_true`: delta_vs_format=0.0, two_sigma=0.0, delta_vs_random=0.0028, verdict=NO-GO
- `gdpo_true`: delta_vs_format=0.0, two_sigma=0.0, delta_vs_random=0.0028, verdict=NO-GO
- `cispo_true`: delta_vs_format=0.0, two_sigma=0.0, delta_vs_random=0.0028, verdict=NO-GO
- `ppo_true`: delta_vs_format=-0.0083, two_sigma=0.0289, delta_vs_random=-0.0056, verdict=NO-GO
- `ppo_rm`: delta_vs_format=-0.0028, two_sigma=0.0096, delta_vs_random=0.0, verdict=NO-GO
- `dpo`: delta_vs_format=-0.9611, two_sigma=0.0948, delta_vs_random=-0.9583, verdict=NO-GO

Bradley-Terry reward model (held-out): pairwise accuracy pending; Spearman vs verifier pending.
PPO with the learned RM, last-5-step train means: proxy 4.5080 ± 0.5857 (n=3), verifier gold 0.9167 ± 0.0764 (n=3).

Profiling (per job, mean over seeds):

| Job | wall s | GPU util % | max GPU mem MiB | GPUs |
|---|---:|---:|---:|---|
| core_profile | 1803 | 59.1 | 39656 | NVIDIA H200, NVIDIA RTX PRO 6000 Blackwell Server Edition |
| rl_cispo_true_profile | 2838 | 39.1 | 27228 | NVIDIA L40S, NVIDIA RTX PRO 6000 Blackwell Server Edition |
| rl_gdpo_true_profile | 2890 | 39.3 | 27310 | NVIDIA L40S |
| rl_grpo_format_profile | 2876 | 39.7 | 20909 | NVIDIA L40S |
| rl_grpo_random_profile | 2823 | 37.9 | 26940 | NVIDIA L40S, NVIDIA RTX PRO 6000 Blackwell Server Edition |
| rl_grpo_true_profile | 2896 | 39.3 | 27310 | NVIDIA L40S |
| rl_ppo_rm_profile | 724 | 42.1 | 34044 | NVIDIA L40S, NVIDIA RTX PRO 6000 Blackwell Server Edition |
| rl_ppo_true_profile | 852 | 35.4 | 31186 | NVIDIA L40S, NVIDIA RTX PRO 6000 Blackwell Server Edition |

