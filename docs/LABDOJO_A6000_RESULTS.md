# LabDojo on an RTX A6000: SFT then multi-turn GRPO (Qwen3-1.7B LoRA, seeds 0-2)

This is the GPU run of the LabDojo training entry point added in #102. Code commit `ebef245`, LabDojo 0.3.0 at `840ac36` (matches the pin). Host: one NVIDIA RTX A6000, torch 2.11.0+cu128, bfloat16. Settings: LoRA r=16, alpha=32 (17,432,576 trainable of 1,738,007,552 parameters); SFT 200 steps, batch 2, lr 1e-4; GRPO 50 steps, group size 4, 2 prompts per step, lr 1e-5, KL beta 0.01, temperature 1.0. SFT demonstrations are 20 replay-verified dev episodes (seeds 0-3, 4 per task, 65 rows). Held-out evaluation uses public seeds 2000 and 2001, 10 episodes per training seed, greedy decoding.

The compact run record is `results/labdojo/a3_labdojo_a6000_summary.json`.

## Held-out strict pass

| seed | before SFT | after SFT | after GRPO | tokens / turns after SFT | tokens / turns after GRPO |
|---|---|---|---|---|---|
| 0 | 3/10 | 5/10 | 5/10 | 540 / 33 | 540 / 33 |
| 1 | 3/10 | 4/10 | 4/10 | 540 / 33 | 700 / 41 |
| 2 | 3/10 | 5/10 | 5/10 | 522 / 32 | 540 / 33 |
| total | 9/30 | 14/30 | 14/30 | | |

Per task, strict pass out of 2 episodes, seeds 0/1/2:

| task | before SFT | after SFT | after GRPO |
|---|---|---|---|
| balance | 2 / 2 / 2 | 2 / 1 / 2 | 2 / 1 / 2 |
| dispatch | 1 / 1 / 1 | 1 / 1 / 1 | 1 / 1 / 1 |
| reader | 0 / 0 / 0 | 2 / 2 / 2 | 2 / 2 / 2 |
| colorimeter | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| queue | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

Before SFT the base model had 38 parse failures per seed (reader 30, colorimeter 8) and averaged 8.6 turns. After SFT there are no parse failures and no replay rejections. The tamper check rejected 20 of 20 altered records at every stage.

GRPO did not change the held-out strict pass of any task in any seed. In seeds 1 and 2 the generated token and turn counts changed after GRPO, so the trajectories were not identical, but the outcomes per task were the same. The driver discards the per-episode rollouts returned by `evaluate` (`scripts/train_labdojo_gpu.py` keeps only the summary: `evals[...], _ = lt.evaluate(...)` before and after SFT, and after GRPO the rollouts are assigned to `after` and then deleted), so it cannot be checked episode by episode for tasks that scored 1/2.

## GRPO training signal

| seed | rollouts strict pass | zero-variance groups | steps with policy-gradient term 0 | mean rollout reward |
|---|---|---|---|---|
| 0 | 346/400 | 87/100 | 37/50 | 0.865 |
| 1 | 326/400 | 73/100 | 24/50 | 0.815 |
| 2 | 351/400 | 85/100 | 37/50 | 0.878 |
| total | 1023/1200 | 245/300 | 98/150 | |

Most GRPO groups had the same reward for all four rollouts, so they gave no policy-gradient signal. GRPO sampled the same dev seeds 0-3 that the SFT demonstrations came from, where the SFT model already passes most rollouts. The held-out failures are on colorimeter and queue: after SFT the actions parse and the records verify, but the episodes do not pass the grader. Both tasks need values computed from observations. The run does not save held-out transcripts, so the failing field is not identified.

## Profiling

| | SFT | GRPO |
|---|---|---|
| mean step time, seed 0 | 0.398 s | 44.88 s |
| mean step time, seeds 1 / 2 | 0.402 / 0.380 s | 45.47 / 45.51 s |
| breakdown, seed 0 | forward 0.144 s, backward 0.247 s, optimizer 0.006 s | generate 35.15 s (78%), logprob forward/backward 8.90 s (20%), env step 0.36 s, replay verify 0.36 s |
| wall time, seed 0 | 93.8 s | 2226.9 s of 2566.0 s for the seed |

- GRPO generation ran at 12.7-12.8 generated tokens/s (from `profile/grpo/steps.jsonl`, warmup step excluded). Turns are generated one sequence at a time.
- nvidia-smi at 1 Hz: mean utilization 26.9-27.9%, median 17%, 14-15% of samples at or above 50%. Peak memory used 26,200 MiB of 46,068 MiB. Torch peak allocated 19.27 GB, reserved 27.10 GB.
- In the seed 0 GRPO torch trace (8-token slice), `cudaLaunchKernel` is 17.1% of self CPU time, which fits decode being limited by kernel launches rather than compute.
- Wall time per seed was 2566 s, 2656 s and 2610 s.

### Nsight Systems

Separate short reruns were profiled with Nsight Systems 2026.6.1 (`--trace=cuda,nvtx,osrt`): 3 SFT steps and 1 GRPO step. They are not part of the measured run. The traced GRPO step took 110.5 s, about 2.5 times the measured mean of 44.88 s, so the busy shares below are lower than in the untraced run.

| | SFT (3 steps) | GRPO (1 step) |
|---|---|---|
| NVTX range | 7.656 s | 110.475 s |
| GPU busy (kernels, memcpy, memset) | 0.433 s (5.7% of the range) | 3.399 s (3.1% of the range) |
| kernels launched | 17,732 | 423,404 |
| mean kernel duration | 24.4 us | 8.0 us |
| `cudaLaunchKernel` CPU time | 0.665 s (72.5% of CUDA API time) | 7.27 s (85.9% of CUDA API time) |

In the GRPO capture, the CPU time in `cudaLaunchKernel` (7.27 s) is about twice the total GPU kernel time (3.378 s). The kernels are many small GEMM and elementwise launches, and the GPU is idle between them. Decode kernels start at 0.63 s and the first backward kernel appears at 87.8 s, which matches the measured split of about 78% generation and 20% logprob forward/backward. Memory copies are negligible (GRPO device-to-device copies take 13.6 ms in total). Both captures point to CPU kernel-launch overhead during single-sequence decode as the limit, which agrees with the torch profiler (self CPU 658.5 ms against self CUDA 104.8 ms in the seed 0 GRPO slice).

In the full-range panels below, the GPU lane looks solid because memset markers are overdrawn at that zoom; memset takes only 6.6 ms in GRPO and 0.4 ms in SFT. The detail panels, about 100 ms wide, show sparse kernel ticks separated by idle gaps.

![A3 LabDojo SFT Nsight Systems timeline](img/a3_sft_timeline.png)

![A3 LabDojo GRPO Nsight Systems timeline](img/a3_grpo_timeline.png)

The reports, `.nsys-rep` files and timeline images are stored with the run outputs. The LoRA adapter weights (`adapter_model.safetensors`, 69,782,384 bytes per seed) are not in the saved results.

## Follow-ups

- Save per-episode held-out rollouts so stage-to-stage changes and the colorimeter/queue failures can be inspected.
- Give GRPO a learning signal: sample episodes outside the SFT demonstration seeds, resample zero-variance groups, or use the graded reward instead of strict pass.
- Batch rollout generation, which takes 78% of each GRPO step while median GPU utilization is 17%.
