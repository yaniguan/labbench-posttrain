# Operator Track Real GPU Results (`data/v0`)

- **Device**: `NVIDIA A100 80GB PCIe` (`79.15 GiB` VRAM, CUDA `12.8`, PyTorch `2.11.0+cu128`, Slurm `g13` job `3439588`)
- **Scratch Checkpoint Root**: `/u/scratch/y/yaniguan/autolab_gpu/labrl_runs/checkpoints/operator` (SHA-256 receipts archived; raw weights kept outside git)

## 1. Training Jobs Summary

| Job | Walltime (s) | Logged Steps | First Loss | Final Loss | Key Held-Out / Eval Metric |
|---|---:|---:|---:|---:|---|
| `operator_bc_toto` | `65.6` | `20000` | `0.1927` | `0.0000` | test MSE `0.01574` vs mean baseline `0.1483` |
| `operator_wm_toto` | `79.5` | `20000` | `0.0032` | `0.0000` | 10-step rollout MSE `0.01713` vs copy-state `0.01494` |
