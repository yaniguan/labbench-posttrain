# Interleaved `protocol-trajectory/v1` + `cu_seqlens` Varlen-Packed `Operator` SFT -> GDPO (`Qwen/Qwen3-1.7B`)

- **Hardware**: `NVIDIA RTX PRO 6000 Blackwell Server Edition / NVIDIA B200-class (g34, g33)` (`94.97 GiB` VRAM, CUDA `12.8`, PyTorch `2.11.0+cu128`, Slurm `g34,g33` job `3928683,3942959`)
- **Seeds**: `[0, 2]` | **Zero-Leakage `SplitGuard`**: `76d3b5342d5b2436` (`0` train/val/test protocol overlap)
- **Corpus**: `140` train / `24` val / `36` test multi-protocol DAG trajectories (median oracle interleave speedup `1.038x`) + `100` train / `60` test `protocol2actions` examples

## 1. SFT Packing Efficiency, `cu_seqlens` Throughput & Zero-Leakage Probe

| SFT Arm | Packing Efficiency | Pad Waste | Active `tok/s` | Speedup vs Padded | Wall (s) | Max Cross-Doc Logit Leakage | Max Cross-Doc Grad Leakage |
|---|---:|---:|---:|---:|---:|---:|---:|
| `naive_padded_traj_sft` | `0.4696` | `0.5304` | `5419.7` | `1.00x` | `95.8` | -- | -- |
| `varlen_cuseqlens_traj_sft` | `0.9915` | `0.0085` | `11069.9` | `2.04x` | `47.9` | `0.000000` | `0.000000` |

## 2. Held-Out `protocol-trajectory/v1` (`check_trajectory`) & `Operator` `protocol2actions` Evaluation (`mean +/- std`)

| Arm | Val Traj NLL | Traj Parse Rate | `check_trajectory` Strict Pass | Op Coverage | Constraint Compliance | Traj Reward (`mean +/- std`) | `protocol2actions` Schema Valid | `protocol2actions` Reward | Operator Macro (`mean +/- std`) | KL to Frozen SFT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_zero_shot` | `1.3766` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` |
| `naive_padded_traj_sft` | `0.0641` | `0.1667` | `0.0000` | `0.1108` | `0.0517` | `0.0650 +/- 0.0561` | `0.9250` | `0.7771` | `0.4210 +/- 0.0075` | `0.0000` |
| `varlen_cuseqlens_traj_sft` | `0.0626` | `0.2083` | `0.0000` | `0.1253` | `0.0758` | `0.0837 +/- 0.0016` | `0.4833` | `0.3812` | `0.2324 +/- 0.1746` | `0.0000` |
| `varlen_cuseqlens_sft_gdpo` | `0.0650` | `0.9305` | `0.0000` | `0.2243` | `0.0140` | `0.0848 +/- 0.0034` | `0.4917` | `0.3856` | `0.2352 +/- 0.1712` | `0.0000` |
