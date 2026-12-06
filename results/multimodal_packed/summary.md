# Wave 8 Multimodal `[molecules]+[physics]` 4D Protocol-Packed `SFT -> DPO -> GDPO` Summary

- **Model**: `Qwen/Qwen3-1.7B` | **Seeds**: `[0, 1, 2]` | **Status**: `COMPLETED`
- **Hardware**: `NVIDIA L40S` (`44.39 GiB`)
- **Zero-Leakage Guards**: `SplitGuard=3c1d07853737108f`, `LAB-Bench eval_only=True` (`0` train/test or LAB-Bench overlap)

## 1. Held-Out `LAB-Bench ProtocolQA` (`eval_only=True`) Across Context Conditions

| Controlled Arm | `Plain` Acc | `Matched [molecules]+[physics]` Acc | `Distractor` Acc | `Matched - Plain` | `Distractor - Plain` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `base_zero_shot` | `0.0556 +- 0.0000` | `0.0648 +- 0.0000` | `0.0463 +- 0.0000` | `+0.0093` | `-0.0093` |
| `text_only_packed_sft` | `0.3333 +- 0.0131` | `0.3704 +- 0.0273` | `0.3611 +- 0.0000` | `+0.0370` | `+0.0278` |
| `mm_packed_sft` | `0.3488 +- 0.0087` | `0.3704 +- 0.0076` | `0.3549 +- 0.0190` | `+0.0216` | `+0.0062` |
| `mm_packed_sft_dpo_gdpo` | `0.2932 +- 0.0492` | `0.2963 +- 0.0524` | `0.2685 +- 0.0545` | `+0.0031` | `-0.0247` |

## 2. Held-Out `BioProBench` 4-Task Macro (`PQA + ORD + ERR + GEN`) & `r_mm_phys` Compliance

| Controlled Arm | `Plain` Macro | `Matched` Macro | `Distractor` Macro | `Matched r_mm_phys (ERR+GEN)` |
| :--- | :---: | :---: | :---: | :---: |
| `base_zero_shot` | `0.2065 +- 0.0000` | `0.2183 +- 0.0000` | `0.2122 +- 0.0000` | `0.7878 +- 0.0000` |
| `text_only_packed_sft` | `0.3561 +- 0.0132` | `0.3485 +- 0.0156` | `0.3349 +- 0.0210` | `0.8654 +- 0.0116` |
| `mm_packed_sft` | `0.3366 +- 0.0108` | `0.3493 +- 0.0215` | `0.3380 +- 0.0157` | `0.8493 +- 0.0240` |
| `mm_packed_sft_dpo_gdpo` | `0.2511 +- 0.0430` | `0.2526 +- 0.0403` | `0.2474 +- 0.0367` | `0.8729 +- 0.0049` |
