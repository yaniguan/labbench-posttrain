# Interleaved `protocol-trajectory/v1` + `cu_seqlens` Varlen-Packed `Operator` SFT -> GDPO (`Qwen/Qwen3-1.7B`)

- **Hardware**: `NVIDIA RTX A6000` (`44.42 GiB` VRAM, CUDA `12.8`, PyTorch `2.11.0+cu128`)
- **Seeds**: `[0, 1, 2]` | **Zero-Leakage `SplitGuard`**: `76d3b5342d5b2436` (`0` train/val/test protocol overlap)
- **Corpus**: `140` train / `24` val / `36` test multi-protocol DAG trajectories (median oracle interleave speedup `1.038x`) + `100` train / `60` test `protocol2actions` examples

## 1. SFT Packing Efficiency, `cu_seqlens` Throughput & Zero-Leakage Probe

| SFT Arm | Packing Efficiency | Pad Waste | Active `tok/s` | Speedup vs Padded | Wall (s) | Max Cross-Doc Logit Leakage | Max Cross-Doc Grad Leakage |
|---|---:|---:|---:|---:|---:|---:|---:|
| `naive_padded_traj_sft` | `0.4696` | `0.5304` | `1716.4` | `1.00x` | `302.5` | -- | -- |
| `varlen_cuseqlens_traj_sft` | `0.9915` | `0.0085` | `3207.7` | `1.87x` | `165.2` | `0.000000` | `0.000000` |

## 2. Held-Out `protocol-trajectory/v1` (`check_trajectory`) & `Operator` `protocol2actions` Evaluation (`mean +/- std`)

| Arm | Val Traj NLL | Traj Parse Rate | `check_trajectory` Strict Pass | Op Coverage | Constraint Compliance | Traj Reward (`mean +/- std`) | `protocol2actions` Schema Valid | `protocol2actions` Reward | Operator Macro (`mean +/- std`) | KL to Frozen SFT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_zero_shot` | `1.3773` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` |
| `naive_padded_traj_sft` | `0.0647` | `0.6944` | `0.0185` | `0.3065` | `0.1233` | `0.1636 +/- 0.1078` | `0.8389` | `0.7398` | `0.4517 +/- 0.0304` | `0.0000` |
| `varlen_cuseqlens_traj_sft` | `0.0645` | `0.5833` | `0.0000` | `0.3057` | `0.1053` | `0.1545 +/- 0.0802` | `0.5500` | `0.4991` | `0.3268 +/- 0.1560` | `0.0000` |
| `varlen_cuseqlens_sft_gdpo` | `0.0638` | `0.9352` | `0.0185` | `0.4945` | `0.1819` | `0.2560 +/- 0.0161` | `0.5611` | `0.5092` | `0.3826 +/- 0.1676` | `0.0027` |
