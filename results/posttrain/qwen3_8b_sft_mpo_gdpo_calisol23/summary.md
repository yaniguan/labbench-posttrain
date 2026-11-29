# 3-Seed `Qwen/Qwen3-8B` Sequential `SFT -> MPO -> GDPO` Summary (`calisol23`)

- Status: `hoffman2_gpu_bf16` (`gpu_results=COMPLETED`)
- Seeds: `[0, 1, 2]` | `SplitGuard` signature: `0061e119b7e1651a`
- Sequential handoffs verified (`MPO <- SFT`, `GDPO <- MPO`, frozen `k3` anchor at `SFT`): `True`
- Hardware: `1x NVIDIA RTX PRO 6000 Blackwell Server Edition` (`94.97 GiB`)
- Note: Executed on Hoffman2 1x NVIDIA RTX PRO 6000 Blackwell Server Edition (94.97 GiB VRAM) using TorchLocalEngine BF16 + LoRA (r=16, alpha=32) + gradient checkpointing under pi_shared24 4-GPU user cap, rather than the 8xA100 Ray/vLLM node_8xa100_colocated cluster profile.

## Zero-DOI-Leakage CALiSol-23 Test Split Progression (`mean +/- std` over 3 seeds)

| Stage / Baseline | `calisol_design` Test | `calisol_predict` Test | Macro Test | KL to Frozen SFT |
|---|---:|---:|---:|---:|
| `best_constant_train` (lookup baseline) | 0.0699 | -- | -- | -- |
| `nearest_train_record` (lookup baseline) | 0.0860 | -- | -- | -- |
| `constant k=5.0, sigma=2.0` (baseline) | -- | 0.3564 | -- | -- |
| Base `Qwen/Qwen3-8B` (zero-shot) | 0.0894 | 0.2992 | 0.1943 | 0.0000 |
| Stage 1: `SFT` | 0.0786 +/- 0.0214 | 0.1721 +/- 0.0404 | 0.1254 +/- 0.0252 | 0.0000 (anchor) |
| Stage 2: `SFT -> MPO` | 0.0841 +/- 0.0119 | 0.2543 +/- 0.0376 | 0.1692 +/- 0.0171 | 0.0242 |
| Stage 3: `SFT -> MPO -> GDPO` | 0.0860 +/- 0.0001 | 0.3637 +/- 0.0403 | 0.2248 +/- 0.0202 | 0.0741 |
