# 3-Seed `Qwen/Qwen3-8B` Sequential `SFT -> MPO -> GDPO` Summary (`bioprobench`)

- Status: `hoffman2_gpu_bf16` (`gpu_results=COMPLETED`)
- Seeds: `[0, 1, 2]` | `SplitGuard` signature: `d82d270d26430a57`
- Sequential handoffs verified (`MPO <- SFT`, `GDPO <- MPO`, frozen `k3` anchor at `SFT`): `True`
- Hardware: `1x NVIDIA RTX PRO 6000 Blackwell Server Edition` (`94.97 GiB`)
- Note: Executed on Hoffman2 1x NVIDIA RTX PRO 6000 Blackwell Server Edition (94.97 GiB VRAM) using TorchLocalEngine BF16 + LoRA (r=16, alpha=32) + gradient checkpointing under pi_shared24 4-GPU user cap, rather than the 8xA100 Ray/vLLM node_8xa100_colocated cluster profile.

## BioProBench Test (`v3`) & Zero-Shot LAB-Bench Transfer Progression (`mean +/- std` over 3 seeds)

| Stage | BioProBench Macro | PQA Test | ORD Test | ERR Test | LAB-Bench Macro | ProtocolQA | CloningScenarios | KL to Frozen SFT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base `Qwen/Qwen3-8B` (zero-shot) | 0.4082 | 0.5430 | 0.3787 | 0.3029 | 0.0046 | 0.0093 | 0.0000 | 0.0000 |
| Stage 1: `SFT` | 0.4602 +/- 0.0089 | 0.5188 | 0.5210 | 0.3407 | 0.3302 +/- 0.0127 | 0.4383 | 0.2222 | 0.0000 (anchor) |
| Stage 2: `SFT -> MPO` | 0.4656 +/- 0.0108 | 0.5287 | 0.5186 | 0.3494 | 0.2712 +/- 0.0322 | 0.3302 | 0.2121 | 0.0213 |
| Stage 3: `SFT -> MPO -> GDPO` | 0.4786 +/- 0.0071 | 0.5221 | 0.5468 | 0.3670 | 0.3455 +/- 0.0063 | 0.3981 | 0.2929 | 0.0509 |
