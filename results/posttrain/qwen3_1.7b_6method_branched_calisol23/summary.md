# 6-Method Branched Post-Training GPU Benchmark — `calisol23` (`Qwen/Qwen3-1.7B`)

- **Hardware**: `NVIDIA L40S` (`44.39 GiB` VRAM, CUDA `12.8`, PyTorch `2.11.0+cu128`, Slurm `g19` job `3439649`)
- **Seeds**: `[0, 1, 2]` | **Handoff Invariant**: All 5 downstream branches (`dpo`, `mpo`, `tropd`, `ppo`, `grpo`) fork from the identical per-seed frozen `SFT` checkpoint (`branch_from_sft=True`).

| Method | `calisol_design` Test (`mean +/- std`) | `calisol_predict` Test (`mean +/- std`) | Macro Test (`mean +/- std`) | Mean KL to Frozen SFT |
|---|---:|---:|---:|---:|
| `best_constant_train` / `k=5,sigma=2` (lookup) | `0.0699` | `0.3564` | -- | -- |
| `nearest_train_record` (lookup) | `0.0860` | -- | -- | -- |
| Base `Qwen/Qwen3-1.7B` | `0.0000` | `0.0000` | `0.0000` | `0.0000` |
| `sft` | `0.0000 +/- 0.0000` | `0.1849 +/- 0.0097` | `0.0924 +/- 0.0049` | `0.0000` |
| `dpo` | `0.0066 +/- 0.0090` | `0.2108 +/- 0.0031` | `0.1087 +/- 0.0038` | `0.2694` |
| `mpo` | `0.0464 +/- 0.0082` | `0.2119 +/- 0.0051` | `0.1291 +/- 0.0061` | `0.1686` |
| `tropd` | `0.0004 +/- 0.0006` | `0.2016 +/- 0.0079` | `0.1010 +/- 0.0040` | `0.0006` |
| `ppo` | `0.0013 +/- 0.0009` | `0.1938 +/- 0.0117` | `0.0976 +/- 0.0062` | `0.0016` |
| `grpo` | `0.0043 +/- 0.0056` | `0.1953 +/- 0.0014` | `0.0998 +/- 0.0034` | `0.0008` |
