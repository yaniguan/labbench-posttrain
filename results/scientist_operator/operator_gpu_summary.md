# Operator Track Real GPU Results (`data/v0`)

- **Device**: `NVIDIA L40S` (`44.39 GiB` VRAM, CUDA `12.8`, PyTorch `2.11.0+cu128`, Slurm `g19` job `3858309`)
- **Scratch Checkpoint Root**: `/u/scratch/y/yaniguan/autolab_gpu/labrl_runs/checkpoints/operator` (SHA-256 receipts archived; raw weights kept outside git)

## 1. Training Jobs Summary

| Job | Walltime (s) | Logged Steps | First Loss | Final Loss | Key Held-Out / Eval Metric |
|---|---:|---:|---:|---:|---|
| `operator_bc_toto` | `65.6` | `20000` | `0.1927` | `0.0000` | test MSE `0.01574` vs mean baseline `0.1483` |
| `operator_wm_toto` | `79.5` | `20000` | `0.0032` | `0.0000` | 10-step rollout MSE `0.01713` vs copy-state `0.01494` |
| `operator_bc_droid_100` | `48.2` | `20000` | `0.1276` | `0.0015` | test MSE `0.13821` vs mean baseline `0.06108` |
| `operator_wm_droid_100` | `53.8` | `20000` | `0.0140` | `0.0003` | 10-step rollout MSE `1.14779` vs copy-state `0.20791` |
