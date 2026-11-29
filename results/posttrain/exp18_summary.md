# GRPO vs GSPO 3-Seed Controlled Experiment Summary

- Execution status: `hoffman2_gpu_bf16`
- GPU status: `COMPLETED`
- Hardware: `1x NVIDIA RTX PRO 6000 Blackwell Server Edition` (`94.97 GiB`, node `g34`, jobs `3404255` & `3404466`)
- Frozen `Qwen/Qwen3-1.7B` Base (pre-RL): BioProBench test macro `0.2135` (PQA `0.3870`, ORD `0.1134`, ERR `0.1400`); LAB-Bench transfer macro `0.1094` (ProtocolQA `0.0370`, CloningScenarios `0.1818`)

| Arm | Advantage | Reward Mode | Seeds | BioProBench Test Macro (mean +/- std) | PQA Test | ORD Test | ERR Test | LAB-Bench Transfer Macro (mean +/- std) | ProtocolQA | CloningScenarios | Mean KL to SFT | Test Gap vs Best Control | GPU Status |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `grpo_true` | `gdpo` | `true` | `[0, 1, 2]` | 0.2247 +/- 0.0087 | 0.3737 | 0.1480 | 0.1525 | 0.1244 +/- 0.0249 | 0.0772 | 0.1717 | 0.0414 | -0.0102 | `COMPLETED` |
| `gspo_true` | `gspo` | `true` | `[0, 1, 2]` | 0.2317 +/- 0.0059 | 0.3766 | 0.1468 | 0.1717 | 0.1209 +/- 0.0159 | 0.0802 | 0.1616 | 0.1695 | -0.0032 | `COMPLETED` |
| `grpo_random_control` | `grpo` | `random` | `[0, 1, 2]` | 0.1900 +/- 0.0269 | 0.3691 | 0.0651 | 0.1358 | 0.0974 +/- 0.0022 | 0.0432 | 0.1515 | 0.0673 | -0.0449 | `COMPLETED` |
| `grpo_format_control` | `grpo` | `format` | `[0, 1, 2]` | 0.2349 +/- 0.0027 | 0.3837 | 0.1243 | 0.1967 | 0.1233 +/- 0.0100 | 0.0648 | 0.1818 | 0.0577 | -0.0000 | `COMPLETED` |
