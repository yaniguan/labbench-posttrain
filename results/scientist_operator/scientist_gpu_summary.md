# Scientist Track Real GPU Results (`data/v0`)

- **Device**: `NVIDIA L40S` (`44.39 GiB` VRAM, CUDA `12.8`, PyTorch `2.11.0+cu128`, Slurm `g19` job `3858309`)
- **Scratch Checkpoint Root**: `/u/scratch/y/yaniguan/autolab_gpu/labrl_runs/checkpoints/scientist` (SHA-256 receipts archived; raw weights kept outside git)

## 1. Training Jobs Summary

| Job | Walltime (s) | Logged Steps | First Loss | Final Loss | Key Held-Out / Eval Metric |
|---|---:|---:|---:|---:|---|
| `scientist_encoders` | `108.2` | `50000` | `1.1114` | `0.0327` | QM9 gap MAE `0.0236` (mean base `0.0379`), spec MSE `0.2875` |
| `scientist_align` | `95.2` | `20000` | `6.9381` | `0.6538` | mol R@1 `0.2578` / R@5 `0.6289`, spec R@1 `0.0588` |
| `scientist_projector` | `616.9` | `3000` | `3.8763` | `1.4112` | held-out soft-token NLL `1.347` |
| `scientist_distill` | `545.3` | `2000` | `0.8352` | `0.1401` | KL `1.4653 -> 0.1272`, CE `0.2052 -> 0.1529` |
| `scientist_sft` | `737.2` | `0` | -- | `0.3839` | -- |
| `scientist_dpo` | `715.4` | `0` | -- | `0.0618` | -- |
| `scientist_rm` | `408.7` | `0` | -- | `0.0013` | RM val acc `1.0`, val loss `0.0` |
| `scientist_grpo` | `264.2` | `0` | -- | `0.0228` | -- |

## 2. Held-Out `data/v0/tasks/sft_test.jsonl` LLM Evaluation

| Checkpoint | `provenance` Reward | `property_qa` Reward | `outcome` Reward | `protocol2actions` Reward | `safety_failure` Reward | Macro Reward |
|---|---:|---:|---:|---:|---:|---:|
| `base_qwen2.5_7b` | `1.2583` | `0.0556` | `0.6667` | `0.3928` | `0.5083` | `0.5763` |
| `scientist_sft` | `1.5000` | `0.6667` | `0.7500` | `0.3285` | `0.7333` | `0.7957` |
| `scientist_dpo` | `1.3083` | `0.0667` | `0.6667` | `0.2928` | `0.0000` | `0.4669` |
| `scientist_grpo` | `1.3083` | `0.0556` | `0.6667` | `0.4926` | `0.4083` | `0.5863` |
| `base_qwen2.5_1.5b` | `0.9333` | `0.0611` | `0.6667` | `0.0258` | `0.0000` | `0.3374` |
| `scientist_distill_student_1.5b` | `1.5000` | `0.6000` | `0.6667` | `0.0000` | `0.7333` | `0.7000` |
