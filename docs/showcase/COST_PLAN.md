# Showcase GPU cost plan (Lambda on-demand prices)

Prices used: RTX 6000 (24 GB) $0.69/h, A6000 (48 GB) $1.09/h, A100 40 GB $1.99/h,
GH200 (96 GB) $2.59/h, H100 SXM (80 GB) $4.89/h.

**Every GPU-hour figure below is an estimate.** No GPU run has been made for this
showcase. The measured inputs are the CPU numbers in the first table. The throughput
assumptions are stated so the pilot can replace them with measurements:
`run_baselines.py --latency` gives tokens/s and s/item, and `steps.jsonl` gives
`rollout_s`, `train_s`, and `tokens_per_s` per step. Re-derive the plan after the pilot.

## Measured inputs (CPU, this repository)

| Quantity | protocol | recovery | design |
|---|---|---|---|
| Prompt tokens, p50 / p99 (approximate counter) | 983 / 1,068 | 8,870 / 18,439 | 2,378 / 3,139 (OOD p99 3,704) |
| Reference completion tokens, p50 / p99 | 846 / 1,618 | 916 / 3,016 | 522 / 860 (OOD p99 1,162) |
| Token budget `ceil(1.3 * p99)` (approximate counter) | about 2,100 | about 3,900 | about 1,120 |
| Dataset build, 8 CPU workers (train_sft 6,000 rows) | 4.3 s | 28 s | 153 s |
| Verifier cost (controls audit: 500 dev items x all controls, 6 workers) | 1.1 s | 3.2 s | 3.7 s |
| Teacher / GP-EI latency per item (1 core) | n/a | teacher 0.06 s | teacher 0.06-0.15 s, GP-EI 1.4-3.2 s |

The token counter is `common.budget.approx_token_count`: one token per digit or
punctuation character, which follows Qwen-style tokenizers that split digits. Recompute
the budgets with the real tokenizer (`run_baselines.py --model ...` writes
`token_budgets.json`). Verifier scoring costs milliseconds per completion, so it does not
matter for GPU cost. Generation and long recovery prompts set the cost.

## Throughput assumptions (estimates, Qwen3-1.7B, bf16, A100 40 GB baseline)

- **SFT, full fine-tune, gradient checkpointing.** About 8 x 1.7e9 FLOPs per token at
  about 40% MFU gives roughly 9k tokens/s. The mean mixed-skill example is about 4.9k
  tokens (protocol 1.9k, recovery 10k, design 2.9k).
- **Rollouts.** `posttrain.rl_common.generate_rollouts` runs HF `generate` one prompt at a
  time, with the group of 8 batched by `--batched-group`. For a 1.7B model this is latency
  bound: about 45 decode steps/s. A group decodes until its longest member stops, about
  1k steps on average across skills, so **one 8-sample group takes about 22 s**. This
  number drives most of the cost.
- **Eval generation.** `HFGenerator`, batch 16-32 (16 for recovery to fit the KV cache):
  about 34 s per batch, about 3 h for 7.5k greedy items.
- **Relative speed vs the A100.** H100 and GH200 2.5x, A6000 0.6x.
- **Memory.** Full fine-tuning with AdamW needs about 20 GB for weights, gradients, and
  optimizer state. Recovery sequences reach about 23k tokens with the completion, and the
  full-vocabulary logits of one such sequence take about 14 GB in fp32. Recovery SFT/GRPO
  at micro-batch 1 therefore needs an 80 GB-class GPU (H100/GH200) or chunked-logit loss.
  On 40-48 GB GPUs, run protocol + design at full length and recovery with
  `--max-length 12288` (truncated traces, which must be reported), or LoRA once peft is
  installed. The RTX 6000 (24 GB) is too small for full fine-tuning of a 1.7B model. Use
  it only for evals.
- **Recovery few-shot.** Three demonstrations push recovery prompts to about 36k tokens.
  `HFGenerator` left-truncates to the context window, which cuts demonstrations. Use
  retrieval-1 for recovery or report the truncation (`prompt_truncated` per item).

## Per-stage estimates (A100 40 GB hours)

| Stage | Work | A100 h (est.) |
|---|---|---|
| Base 1.7B baselines: dev n=200/skill, 0- and 3-shot, greedy + k=4 | 6k generations | 4 |
| Pilot (configs/showcase/pilot.yaml) | SFT 400 x 16 (31M tokens) 1.0 h; filter 900 groups 5.5 h; GRPO 60 steps x 8 groups + train 3.9 h | 10.4 |
| Full SFT: 1,500 steps x 16 examples | about 118M tokens | 3.6 |
| GRPO filter: 1,000 prompts/skill x 8 samples | 3,000 groups | 18.3 |
| GRPO, 1 seed: 150 steps x 8 prompts x 8 samples (true reward) | rollout about 3 min/step + train about 1 min/step | 10 |
| GRPO format-reward control arm, 1 seed, same length | same | 10 |
| Eval of one checkpoint: dev/test_id/test_ood greedy (7.5k items) | batch 16-32 | 3 |
| Larger baselines: Qwen3-8B and Qwen2.5-7B-Instruct, dev n=200/skill, 0- and 3-shot greedy | 2 models x 2 settings x 600 items | 8 |
| Nsight profiling: 6 GRPO steps + 10 SFT steps under nsys, plus export | short runs and about 20% tracing overhead | 1 |

The spec asks for 2,000 filter candidates per skill and 300 GRPO steps x 16 prompts.
With HF-generate rollouts, that schedule costs about 37 h (filter) and about 40 h per
seed (GRPO) on an A100, which these budgets cannot cover. The plans use 1,000 candidates
per skill and 150 x 8 GRPO steps. A 33% keep rate gives about 1,000 kept prompts, close
to the 1,200 prompt draws of a 150 x 8 run. A faster rollout engine (vLLM, not integrated
here) would be needed for the full schedule.

## Plans

| Plan | GPU | Contents (GPU h, est.) | GPU h | Cost (est.) |
|---|---|---|---|---|
| **$100** | A6000 48 GB ($1.09/h) | base baselines 6; pilot 17; full SFT with recovery at 12k context 6; filter 500/skill 15; GRPO 1 seed x 150 steps 17; format control 75 steps 8; eval 3 checkpoints 15. No 8B baselines; torch profiler instead of nsys. | 84 | $92 |
| **$250** | A100 40 GB ($1.99/h) | base baselines 4; pilot 10.5; full SFT (recovery at 12k) 3.6; filter 1,000/skill 18.3; GRPO 2 seeds 20; format control 10; eval 4 checkpoints 12; Qwen3-8B baselines 4; nsys 1; 15% contingency 12.5 | 96 | $191 |
| **$500** | H100 SXM 80 GB ($4.89/h) for training, A100 for evals | H100: pilot 4.2, full SFT at full 24k context 1.5, filter 1,000/skill 7.3, GRPO 3 seeds x 150 steps 12, format control 4, nsys 0.5 (29.5 h, $144). A100: base baselines 4, eval 5 checkpoints 15, 8B and 7B baselines 8, contingency 15 (42 h, $84). | 71.5 | $228; the remaining about $270 covers 300 x 16 GRPO seeds (about 16 H100 h, about $78, each) |

GH200 ($2.59/h, 96 GB) is the best value for the long recovery contexts if it is
available. With the same 2.5x speed assumption, the $500 H100 block costs about $76 on a
GH200. The GH200 is an ARM host, so check that the torch and transformers wheels install
before committing to it.

## What the pilot must measure before spending the rest

1. Real token budgets with the Qwen tokenizer (`token_budgets.json`).
2. Rollout seconds per GRPO step and generated tokens/s (`steps.jsonl`). If rollouts take
   more than 70% of the step time, prefer fewer steps over a larger group.
3. Peak memory for recovery SFT at the chosen `--max-length` (`gpu_mem_peak_gb`).
4. The go/no-go gates in `pilot.py`. A no-go stops spending after about $10-20.
