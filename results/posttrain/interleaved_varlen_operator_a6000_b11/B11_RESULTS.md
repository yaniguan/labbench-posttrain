# B11: interleaved trajectory and varlen-packed Operator SFT -> GDPO on an RTX A6000 (Qwen3-1.7B, seeds 0-2)

B11 reran the interleaved `protocol-trajectory/v1` + `cu_seqlens` varlen-packed Operator benchmark (`scripts/posttrain/run_interleaved_varlen_operator_gpu.py`) with `--eval-max-new-tokens 1792`, on one NVIDIA RTX A6000 (Lambda host). Code commit `da5cda6`. Model Qwen/Qwen3-1.7B with LoRA r=16 (17,432,576 trainable of 1,738,007,552 parameters). Seeds 0, 1 and 2. The run files are in `results/posttrain/interleaved_varlen_operator_a6000_b11/`.

Corpus: 140 train / 24 val / 36 test multi-protocol trajectories and 100 train / 60 test `protocol2actions` examples. SplitGuard signature `76d3b5342d5b2436`. Oracle completion lengths on the 36 test trajectories: p50 619, p95 1629, max 1719 tokens, so 1792 covers all of them.

## SFT packing and throughput

Means over 3 seeds.

| SFT arm | packing efficiency | pad waste | active tokens/s | speedup vs padded | wall s |
|---|---:|---:|---:|---:|---:|
| naive padded | 0.4696 | 0.5304 | 1716.4 | 1.00x | 302.5 |
| varlen cu_seqlens | 0.9915 | 0.0085 | 3207.7 | 1.87x | 165.2 |

The cross-document logit and gradient leakage probes for the varlen arm are both 0.0.

## Evaluation as recorded

The recorded `summary.md` scores the two SFT arms at the default 1024-token budget, because the runner did not pass `--eval-max-new-tokens` to them (#106, fixed in #107). The base and GDPO arms were scored at 1792.

| arm | eval budget | parse rate | strict pass | trajectory reward | protocol2actions schema valid | operator macro reward |
|---|---|---:|---:|---:|---:|---:|
| base zero-shot | 1792 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| naive padded SFT | 1024 | 0.6944 | 0.0185 | 0.1636 +/- 0.1078 | 0.8389 | 0.4517 +/- 0.0304 |
| varlen cu_seqlens SFT | 1024 | 0.5833 | 0.0000 | 0.1545 +/- 0.0802 | 0.5500 | 0.3268 +/- 0.1560 |
| varlen cu_seqlens SFT + GDPO | 1792 | 0.9352 | 0.0185 | 0.2560 +/- 0.0161 | 0.5611 | 0.3826 +/- 0.1676 |

## SFT arms re-scored at 1792 tokens

After the benchmark, the saved SFT checkpoints were re-scored at 1792 tokens. Values are recorded at 1024 -> re-scored at 1792. Each seed has 36 test trajectories.

| seed | arm | parse rate | strict pass | trajectory reward | operator macro reward |
|---|---|---|---|---|---|
| 0 | padded SFT | 0.5278 -> 0.5278 | 0 -> 0 | 0.0188 -> 0.0225 | 0.4175 -> 0.4194 |
| 0 | varlen SFT | 0.7222 -> 0.7222 | 0 -> 0 | 0.1992 -> 0.1809 | 0.4956 -> 0.4864 |
| 0 | GDPO (1792) | 0.9444 | 0.0556 | 0.2774 | 0.5347 |
| 1 | padded SFT | 0.6944 -> 0.7500 | 0 -> 0 | 0.1947 -> 0.1818 | 0.4461 -> 0.4396 |
| 1 | varlen SFT | 0.2222 -> 0.3056 | 0 -> 0 | 0.0419 -> 0.0535 | 0.3655 -> 0.3713 |
| 1 | GDPO (1792) | 0.9167 | 0 | 0.2386 | 0.4639 |
| 2 | padded SFT | 0.8611 -> 0.8889 | 0.0556 -> 0.0556 | 0.2773 -> 0.2806 | 0.4914 -> 0.4931 |
| 2 | varlen SFT | 0.8056 -> 0.8333 | 0 -> 0 | 0.2223 -> 0.2306 | 0.1193 -> 0.1305 |
| 2 | GDPO (1792) | 0.9444 | 0 | 0.2519 | 0.1492 |
| mean | padded SFT | 0.6944 -> 0.7222 | 0.0185 -> 0.0185 | 0.1636 -> 0.1616 | 0.4517 -> 0.4507 |
| mean | varlen SFT | 0.5833 -> 0.6204 | 0 -> 0 | 0.1545 -> 0.1550 | 0.3268 -> 0.3294 |
| mean | GDPO (1792) | 0.9352 | 0.0185 | 0.2560 | 0.3826 |

- Re-scoring the SFT arms at 1792 changes the means only slightly. Strict pass is unchanged: the only strict passes in either SFT arm are seed 2 padded, 2 of 36, at both budgets.
- At the same 1792 budget, GDPO is above varlen SFT on parse rate (0.9352 vs 0.6204) and trajectory reward (0.2560 vs 0.1550). GDPO strict pass is 0.0185 (2 of 108, seed 0 only), and both valid GDPO schedules have speedup 1.0.
- In seed 2, protocol2actions schema validity is 0.0167 for varlen SFT and 0.05 for GDPO, which pulls their operator macro rewards down to 0.1305 and 0.1492. The GDPO macro mean (0.3826) is below the padded SFT macro mean (0.4507 at 1792).
- GDPO final KL to the frozen SFT model is 0.0023, 0.0026 and 0.0032 for seeds 0-2. The zero-variance group fraction is 0.075, 0.1313 and 0.075.

## Reproduction check at 1024 tokens did not match

As a check, the re-scoring also re-evaluated the seed 0 padded SFT checkpoint at 1024 tokens. It did not match the recorded 1024 result (`matches_recorded: false`):

| metric | recorded at 1024 | rerun at 1024 | rerun at 1792 |
|---|---:|---:|---:|
| parse rate | 0.5278 | 0.4444 | 0.5278 |
| op coverage | 0.0388 | 0.0447 | 0.0447 |
| constraint compliance | 0.0117 | 0.0152 | 0.0152 |
| trajectory reward | 0.0188 | 0.0225 | 0.0225 |
| operator macro reward | 0.4175 | 0.4194 | 0.4194 |
| val trajectory NLL | 0.0652 | 0.0653 | 0.0653 |

The parse rate differs by 3 of 36 trajectories. The protocol2actions metrics are identical. The 1024 rerun matches the 1792 rerun on every trajectory metric except parse rate. The checkpoint sha256 is the same as recorded (`d1b6eb1b...`), and the re-scoring ran from a different checkout than the training run. The files do not show the cause. Because the rerun differs from the recorded evaluation by about as much as the 1024 vs 1792 differences, small per-seed changes between the two budgets should not be read as budget effects.

The first re-scoring attempt failed with exit code 1 because `data/v0/tasks/sft_train.jsonl` was missing in that checkout (`reeval_sft_1792/failed_first_attempt/`). The retry completed with nothing skipped.

## Checkpoints

Nine checkpoints were saved, three per seed: `naive_padded_sft.pt`, `varlen_cuseqlens_sft.pt` and `varlen_cuseqlens_sft_gdpo.pt`, 69.9 MB each, 628,865,271 bytes in total. Their sha256 values are in `checkpoints_sha256.txt` and match the `adapter_receipts` in the seed reports. The checkpoint files themselves are not committed.

## Profiling

PyTorch profiler over 6 steps: mean step time 0.40056 s (steps 1-5; warm-up step 0 took 1.213 s), peak GPU memory 15.31 GB. In `profile/top_ops.txt`, `aten::mm` is 45.87% of self CUDA time and `aten::copy_` 17.05%.

nvidia-smi over the whole instance run (34,720 samples): mean utilization 32.8%, peak memory 44,590 of 46,068 MiB.

### Nsight Systems

A separate short rerun of varlen packed SFT was profiled with Nsight Systems 2026.6.1 (`--trace=cuda,nvtx,osrt`). It is not part of the measured run.

| | value |
|---|---|
| NVTX range | 1.795 s |
| varlen packed training batch | 1.725 s |
| optimizer step | 0.195 s |
| GPU busy (kernels, memcpy, memset) | 1.236 s (72.6% of the GPU span) |
| kernels launched | 6,191, total 1.235 s |
| largest kernel | memory-efficient attention backward, 40.6% of kernel time (28 calls, about 17.9 ms each) |
| `cudaLaunchKernel` | 71.2% of CUDA API time |
| `cudaMalloc` | 21.3% of CUDA API time |

The timeline shows the GPU busy almost continuously during the training batch, so the SFT training step is limited by GPU compute, mainly the attention backward kernel, rather than by kernel launches.

![B11 interleaved varlen training Nsight Systems timeline](nsys/b11_timeline.png)
