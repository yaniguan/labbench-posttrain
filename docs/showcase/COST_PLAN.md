# Showcase GPU cost plan

**Every GPU-hour and dollar figure in this file is an estimate.** No GPU run has been made for this
showcase. The measured inputs (first table) come from this repository on CPU. The throughput assumptions
are stated so the pilot can replace them with measurements: the pilot writes rollout seconds, tokens/s, and
peak memory per step to `runs/showcase/pilot/grpo/steps.jsonl`. Re-derive the full-run plan from those numbers
before spending past the pilot.

Hard constraint: **$100 total**, about one day of wall-clock time.

## Recommendation: one H100 SXM 80GB ($4.89/h), Qwen3-1.7B, LoRA first

| | Estimate |
|---|---|
| Pilot no-go (setup, data, leakage, controls, CPU baselines, base 1.7B and Qwen3-8B baselines, pilot SFT + eval, variance check, short GRPO, gates) | about 1.5 h, **about $7** (about $11 if vLLM does not install and the batched HF engine is used) |
| Pilot go, then full run (SFT, filter, GRPO true reward, format control, evals, latency, closed-loop demo, Nsight) | about 6.5 h total, **about $32** with vLLM; about 12-14 h, **about $60-70** with the batched HF engine |
| Budget guard in `run_lambda.sh` | stops at $90 of estimated spend (`BUDGET_USD`), leaving $10 for provisioning, download, and teardown |

Why this GPU:

- **80 GB removes the memory risks.** If LoRA misses the SFT gate, the pilot falls back to full fine-tuning
  (`pilot_sft_full`). Full fine-tuning of 1.7B with AdamW (about 20-27 GB), the frozen KL reference (3.4 GB),
  a colocated vLLM engine (`--vllm-gpu-mem 0.35`, 28 GB), and 8k-token recovery sequences (full-vocabulary
  fp32 logits about 5 GB) do not fit on a 40 GB A100 or a 48 GB A6000 together.
- **Decode bandwidth.** GRPO rollouts, the variance filter, and evals are decode-bound. HBM bandwidth is
  3.35 TB/s (H100 SXM), 2.0 TB/s (H100 PCIe), 1.55 TB/s (A100 40GB), and 0.77 TB/s (A6000). Per dollar the
  four GPUs are within about 20% of each other on this workload, but only the H100s finish within a day if
  vLLM fails to install and generation falls back to batched HF `generate`.
- **The H100 PCIe ($3.79/h)** has the same memory but about 60% of the SXM decode bandwidth. It is a reasonable
  substitute (estimated total about $30 with vLLM, $65-75 without).

Alternatives (same schedule, estimates):

| GPU | $/h | Relative speed (decode / train, vs A100) | Total h (vLLM / HF engine) | Total $ (vLLM / HF engine) | Risk |
|---|---|---|---|---|---|
| A6000 48GB | 1.09 | 0.5 / 0.6 | 26 / 50 | 28 / 55 | does not finish in a day without vLLM; full fine-tune fallback does not fit with colocated vLLM |
| A100 40GB | 1.99 | 1.0 / 1.0 | 16 / 30 | 32 / 60 | full fine-tune fallback does not fit with colocated vLLM; long without vLLM |
| H100 PCIe 80GB | 3.79 | 1.3 / 2.0 | 8 / 17 | 30 / 65 | fine |
| **H100 SXM 80GB** | **4.89** | **2.2 / 2.7** | **6.5 / 13** | **32 / 65** | fine |

## Measured inputs (CPU, this repository)

| Quantity | protocol | recovery | design |
|---|---|---|---|
| Zero-shot prompt, Qwen3 tokenizer, p50 / p99 / max (dev + test_ood, n=400) | 697 / 758 / 778 | 3,194 / 5,130 / 5,341 | 1,802 / 2,598 / 2,613 |
| 3-shot (fixed) prompt, Qwen3 tokenizer, p50 / p99 / max | 2,924 / 2,985 / 3,005 | 10,665 / 12,601 / 12,812 | 6,430 / 7,226 / 7,241 |
| Reference completion p99, Qwen3 tokenizer (train_sft, n=500) | 993 | 1,620 | 590 |
| Token budget `ceil(1.3 * p99)` (Qwen3 tokenizer) | about 1,300 | about 2,100 | about 770 |
| Recovery zero-shot prompt before compaction, approximate counter, p50 / p99 | | 9,122 / 18,449 | |

The token counts used the Qwen3-1.7B tokenizer files (tokenizer only, about 11 MB) from a local checkpoint;
`run_baselines.py` recomputes the budgets with the model's tokenizer on the GPU machine
(`token_budgets.json`). With the compact recovery trace (README, "Recovery prompt"), the longest SFT example is
about 7k tokens, so `max_length` is 8,192 (it was 24,576), and 3-shot prompts fit a 16k context.

Rollout engine on CPU, tiny LM, 16 prompts x group 8 x 24 new tokens: previous path
(`posttrain.rl_common.generate_rollouts`, one `generate` call per prompt sample) 33.8 s, batched engine
(`--engine hf`) 6.3 s. The ratio on a GPU will differ; the pilot measures it.

## Throughput assumptions (estimates, Qwen3-1.7B, bf16, H100 SXM)

- **Generation with vLLM:** about 6k generated tokens/s for 1.7B at large batch with 2-5k-token prompts and
  prefix caching; about 2k tokens/s for Qwen3-8B. Batched HF `generate` (`--engine hf`): about 1.5k tokens/s
  for 1.7B. Mean generated length about 900 tokens across skills (greedy, trained); base models often run to
  the budget, so baselines assume about 1,500.
- **Training:** LoRA r=64 with gradient checkpointing, about 20k tokens/s; full fine-tuning about 15k tokens/s.
  Mean SFT example about 3.2k tokens (protocol 1.7k, recovery 4.8k, design 2.4k).
- **GRPO step (8 prompts x 8 samples):** rollouts about 12 s (vLLM, including the weight sync), scoring under
  1 s (the verifiers take milliseconds), policy plus reference forward/backward about 10 s.

## Per-stage estimates (H100 SXM hours; `EST_H` in run_lambda.sh)

| Stage | Work | h (est.) |
|---|---|---|
| setup | venv, pinned torch / vLLM / transformers / peft, nsys install | 0.25 |
| gpu_smoke | 3 LoRA SFT steps, 2 GRPO steps with rollouts, one eval generation, 2-step nsys capture (Qwen3-1.7B) | 0.15 |
| data / leakage / controls / cpu_baselines | CPU-bound; skipped if uploaded data matches `manifest.json` | 0.28 |
| base_baselines | Qwen3-1.7B, dev n=100/skill: 0-shot greedy, 3-shot greedy + k=4 | 0.30 |
| large_baselines | Qwen3-8B, dev n=50/skill, 0- and 3-shot greedy | 0.30 |
| large_baselines_optional | Qwen2.5-7B-Instruct, same (budget guarded) | 0.25 |
| pilot_sft / pilot_sft_eval | LoRA, 120 steps x 16 (about 6M tokens); greedy dev n=100/skill | 0.23 |
| pilot_sft_full | only if LoRA misses the SFT gate on some skill | (0.25) |
| pilot_variance / pilot_grpo | 32 prompts/skill x 8 samples; 8 GRPO steps x 6 x 8 | 0.28 |
| **Pilot total (no-go point)** | | **about 1.5 h, about $7** |
| full_sft | LoRA, 1,200 steps x 16 (about 61M tokens) | 1.0 |
| full_sft_eval | dev + test_id + test_ood, all items, greedy (7.5k generations) | 0.4 |
| full_filter | 400 train_grpo prompts/skill x 8 samples | 0.5 |
| full_grpo_s0 | 200 steps x 8 prompts x 8 samples, true reward | 1.6 |
| full_grpo_format | format-only reward control, 100 steps (budget guarded) | 0.8 |
| full_grpo_s1 | second seed (budget guarded; skipped first) | (1.6) |
| full_grpo_eval | evals of the GRPO runs plus paired comparisons | 0.8 |
| export / latency / closed_loop / profile / report | adapter export, tokens/s, closed-loop demo, Nsight + torch profiler on 6 SFT and 4 GRPO steps | 0.6 |
| **Full total after go** | | **about 5 h, about $25** |

With the batched HF engine instead of vLLM, the generation-heavy stages (baselines, evals, filter, rollouts)
take about 3-4x longer: total about 13 h, about $65. The budget guard skips the optional stages first.

The gpu_smoke stage adds about 0.15 h (about $0.75, estimate) to every new instance. Reusing the baselines of
an earlier run (`REUSE_FROM`, see the README) skips cpu_baselines and, when listed, the GPU baseline stages;
on the first H100 run those took 463 s, 613 s, 1,620 s, and 326 s (measured wall time, about 50 min).

## What the pilot must measure before the full run

1. Generated tokens/s and rollout seconds per GRPO step (`steps.jsonl`: `rollout_s`, `tokens_per_s`) and which
   engine ran (`summary.json`: `engine_status`). If rollouts take more than 70% of the step time, prefer
   fewer steps over a larger group.
2. Peak memory for LoRA SFT at `max_length` 8,192 (`gpu_mem_peak_gb`).
3. Real token budgets (`token_budgets.json`).
4. The per-skill gates (`results/showcase/pilot/gates.json`). A no-go stops the job at about $7-11.
