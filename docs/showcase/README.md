# Auto-lab scientist showcase: small-LLM post-training on three verified lab skills

This showcase post-trains a small open model (target: Qwen3-1.7B) on three
liquid-handling lab skills. Each skill has a deterministic simulator and a verifier,
so every reward and every reported number comes from executing the model's output,
not from matching text. Chemistry is limited to a benign teaching-lab allowlist (water,
salts, sugars, glycerol, dilute ethanol, buffers, food dyes, pH indicators).

| Skill | Input | Output | Verifier |
|---|---|---|---|
| `protocol` (skill 1) | natural-language goal plus deck, pipettes, tip racks, limits | `{"actions": [...]}` transfer/primitive protocol | runs the protocol in `liquid_sim` and checks concentrations and volumes, contamination, precision, tips and time |
| `recovery` (skill 2) | run trace up to a failure, deck state, well targets | diagnosis, affected wells, recovery actions | replays the hidden fault state and scores the diagnosis, the recovered wells, collateral damage, and cost |
| `design` (skill 3) | experiment history on a closed-form physical-chemistry landscape | analysis plus the next batch of conditions | regret of the batch against a random batch of the same size, information gain, honest prediction, feasibility from stocks |

Code: `src/labpt/showcase/` (simulator, skills, `datasets.py`, `controls.py`, `arms.py`,
`evaluation.py`, `training.py`, `telemetry.py`, `gen_engine.py`, `skill2_recovery/compact.py`).
Scripts: `scripts/showcase/`. Tests: `tests/showcase/`.

## Data

`scripts/showcase/build_datasets.py` writes `data/showcase/<skill>/<split>.jsonl` and
`manifest.json` (counts, sha256, generation time, reference source, token statistics).
Each row holds the generator item, the zero-shot chat `messages`, and the SFT `reference`
completion:

- skill 1: the oracle compiler output;
- skill 2: the generator-truth oracle recovery;
- skill 3: the teacher output if it strict-passes or scores at least 0.85, else the oracle.

`reference_source` records which one each row uses. Every row passes a public-prompt
check: the parsed task turn must equal the public task view (`public_input(item)`; for
recovery, its compact view) and must contain no hidden or gold key. After the build, rows whose prompt hash or scenario signature repeats an earlier
split are dropped, in the order dev, test_id, test_ood, train_sft, train_grpo, so
eval rows always win.

Skill 3 task text is almost all numbers. Its number-normalized prompt hash only names the
template shape (landscape, factor set, batch size), and it collides even between the two
frozen eval splits (dev/test_id: 230 shared hashes). Skill 3 is therefore deduplicated and
gated on the exact task-text hash plus the scenario signature (latent parameters to 3
significant figures). Its normalized-hash overlap is reported in `leakage.json` as
information only.

OOD axes (asserted absent from train by `check_leakage.py`):

- skill 1: 8 held-out template families; 11-12 point dilutions;
- skill 2: held-out fault pairs; 3-fault items are about 10% of train;
- skill 3: 5-6 factors (train 2-4); unseen indicator (phenol red) and salt (KCl).

## Pipeline

```bash
export PYTHONPATH=.:src
python scripts/showcase/build_datasets.py              # full build, about 8 min on 8 cores
python scripts/showcase/check_leakage.py               # results/showcase/leakage.json, nonzero exit on failure
python scripts/showcase/audit_controls.py --n 500      # results/showcase/controls.json
python scripts/showcase/run_baselines.py               # CPU arms on dev/test_id/test_ood
python scripts/showcase/run_baselines.py --model Qwen/Qwen3-1.7B --few-shot 3 --k 4 --splits dev   # base LLM arm (GPU)
python scripts/showcase/headroom_gate.py               # pre-registered gate, before any training
python scripts/showcase/check_recovery_compact.py      # compact recovery prompt: lengths, round trip, teacher/heuristic scores
python scripts/showcase/pilot.py --stage all           # pilot with per-skill go/no-go gates (configs/showcase/pilot.yaml)
python scripts/showcase/full_run.py --stage full_sft   # full-run stages for the skills that passed (configs/showcase/full.yaml)
bash   scripts/showcase/run_lambda.sh                  # staged job on one provisioned GPU (never creates instances)
python scripts/showcase/demo_closed_loop.py            # design -> protocol -> faulted run -> recovery -> next design
python scripts/showcase/smoke_cpu.py                   # end-to-end CPU smoke with the repo tiny LM
python scripts/showcase/report_tables.py               # markdown tables from the result files
```

Training reuses the repository trainers unchanged:

- `train_sft.py` wraps `posttrain.sft.train_sft`: chat-template prompts, completion-only
  loss, full fine-tuning (LoRA only if peft is installed), HF checkpoint, per-step JSONL,
  torch profiler via `labpt.profiling`, NVTX.
- `train_grpo.py` wraps `posttrain.grpo.train_grpo`: true or format-only reward, group 8,
  dynamic sampling, KL to the SFT reference, zero-variance abort rule. Per-step JSONL
  carries reward components, strict rate, KL, grad norm, zero-variance fraction, response
  length, truncation, rollout/score/fwd-bwd/optimizer seconds, tokens/s, and peak memory.
  NVTX ranges label `rollout`, `score`, `fwd_bwd`, and `opt`.
- `filter_grpo_prompts.py` applies the variance filter: keep a prompt when its mean reward
  is in [0.15, 0.85] and its std is at least 0.05.
- `eval.py` evaluates checkpoints and runs paired comparisons (paired bootstrap, McNemar).
- `export_checkpoint.py` exports a checkpoint for serving.
- `demo.py` shows before/after outputs; `--reference` works with no model.
- `demo_closed_loop.py` chains the three skills (see "Closed-loop demo").
- `profile_nsys.sh` runs Nsight Systems (NVTX ranges, stats CSVs, `.nsys-rep` timeline), falling back to
  the torch profiler; `profile_summary.py` adds throughput, step-time breakdown, and GPU sampling.

### Generation engine (`--engine {auto,vllm,hf,legacy}`)

`run_baselines.py`, `eval.py`, `filter_grpo_prompts.py`, `demo.py`, `demo_closed_loop.py`, and
`train_grpo.py` take `--engine`. `auto` uses vLLM when it is importable with CUDA, else batched HF
`generate`: every prompt x sample is one left-padded row, rows are sorted by length and packed under a
token budget. Any engine error falls back to the previous path (`HFGenerator` for evals,
`posttrain.rl_common.generate_rollouts` for GRPO, also selectable as `legacy`), and `engine_status`
records it in the summaries. For GRPO the engine replaces `posttrain.grpo.generate_rollouts` and
returns the same `Rollout` objects: token ids, completion mask, truncation flag, and the per-token
sampling logprobs (recorded under `softmax(logits / T)` by a logits processor; a CPU test checks them
against a forward pass to 1e-4). With vLLM the policy weights (LoRA merged temporarily) are copied into
the engine before every rollout call. Only the CPU path is tested here; the vLLM path is untested until
the GPU run.

vLLM start-up and GPU memory. The first H100 run lost its first vLLM engine start in every
`run_baselines.py` invocation to "Cannot re-initialize CUDA in forked subprocess": vLLM forked its engine
process after CUDA had been initialized in the parent. `VLLMCore` now sets
`VLLM_WORKER_MULTIPROC_METHOD=spawn` before vLLM is imported (`run_lambda.sh` exports it too), and GRPO
keeps the engine in-process for weight sync. Eval engines are cached and reused across arms in one process
instead of one engine per arm; a failed engine is shut down before the HF fallback model is loaded, an HF
fallback model is released before a new engine starts, and `close_engines()` runs at the end of
`run_baselines.py`, `eval.py`, and `filter_grpo_prompts.py`. Batched HF `generate` bounds each batch by an
estimate of KV-cache, activation, and attention memory against free GPU memory and, on CUDA OOM, splits
the batch in half and retries. Summaries record `engine_used`, the engine that produced the outputs.

### LoRA

`train_sft.py --lora --lora-r 64 --lora-alpha 128` saves the adapter (`<out>/adapter`) and a merged
copy (`<out>/hf`, used by vLLM and evals). `train_grpo.py --lora --init-adapter <sft>/adapter` keeps
training that adapter, so the final artifact is one small adapter on the base model; the KL reference
is the frozen SFT policy. peft is not installed on this machine, so the LoRA paths are untested here;
the setup stage installs it on the GPU machine.

### Staged GPU job (`run_lambda.sh`)

Stages: setup, data (skipped when uploaded data matches `manifest.json`), gpu_smoke, leakage, controls,
cpu_baselines, base_baselines (Qwen3-1.7B), large_baselines (Qwen3-8B; Qwen2.5-7B-Instruct optional),
headroom_gate, pilot_sft (LoRA), pilot_sft_eval, pilot_sft_full (only if LoRA misses the gate),
pilot_variance, pilot_grpo, pilot_gates, then for the passing skills only: full_sft, full_sft_eval,
full_filter, full_grpo_s0, full_grpo_format and full_grpo_s1 (optional), full_grpo_eval, final_select
(by dev strict, never test), export (adapter), latency, closed_loop, profile, report.

An external supervisor can watch `results/showcase/stages/<stage>.{started,done,failed,skipped}`,
`stages/CURRENT`, `stages/JOB_DONE` / `JOB_STOPPED`, `logs/<stage>.log`, and
`results/showcase/metrics_live.json` (refreshed every 30 s by `live_metrics.py`: stage, step, loss,
reward, strict rate, KL, tokens/s, last GPU sample, estimated spend). Per-step JSONL stays in
`runs/showcase/**/steps.jsonl`. Profiling lands in `results/showcase/profile/`: `gpu_samples.csv`
(nvidia-smi every 5 s for the whole job), `nsys_sft/` and `nsys_grpo/` (`showcase.nsys-rep` plus
`stats_*.csv`), `torch_sft/` and `torch_grpo/` (`trace.json`), and `summary.{json,md}`. A budget guard
skips optional stages, and stops before a required one, when the estimated spend would pass
`BUDGET_USD` (default $90). Exit 3 means a pilot no-go.

**Pinned environment.** Setup installs `scripts/showcase/requirements-gpu.txt` (torch 2.14.0, vllm 0.36.0,
transformers 5.27.1, peft 0.22.0, accelerate 1.16.0) with `requirements-gpu.lock.txt` as constraints
(the full set resolved together with `requirements.txt` for Python 3.12), then
`env_report.py --check` writes `results/showcase/env.json` (installed versions, CUDA build, driver, nsys)
and fails setup if a pinned package has another version. torch 2.14.0 and vllm 0.36.0 are what the first
run installed unpinned; the other pins are the newest versions compatible with them when pinned.

**GPU smoke (`gpu_smoke.py`, a few minutes, before anything expensive).** With the pilot settings at tiny
sizes: 3 LoRA SFT steps of Qwen3-1.7B with gradient checkpointing and NVTX, 2 GRPO steps from that adapter
with real rollouts, one greedy eval generation of the SFT checkpoint, and a two-step Nsight Systems capture.
It checks finite losses, logged steps, generated tokens, that GRPO and eval ran on vLLM when vLLM is
available, and that the nsys report has the `fwd` NVTX range; it writes `results/showcase/gpu_smoke.json`.
On failure the job writes `stages/gpu_smoke.failed` and `stages/JOB_SMOKE_FAILED` and exits 5, without
`JOB_DONE` or `JOB_STOPPED`: the job is not finished, and rerunning `run_lambda.sh` after a fix resumes at
gpu_smoke. `SMOKE_ARGS="--allow-no-nsys"` or `"--allow-fallback"` relaxes the nsys or engine check.

**Baseline reuse.** `baseline_cache.py stamp` records, next to the baselines, the dataset manifest hash, a
hash of the scoring and prompt code (`src/labpt/showcase` without the generation engine and training
telemetry), the stage settings, and the engine of every LLM arm; the job stamps `results/showcase` after
each baseline stage. With `REUSE_FROM=<earlier results/showcase>`, the stages in `REUSE_STAGES` (default
`cpu_baselines`; list `base_baselines large_baselines large_baselines_optional` to reuse GPU baselines)
are restored instead of run when the hashes and settings match and the stored files validate: record
counts, record ids equal to the current split items, no verifier exceptions, re-scoring with the current
verifiers reproduces the stored totals (every LLM record, the first 50 of each CPU arm), and every LLM arm
names its engine. Otherwise the stage runs.

One repository change was needed. `posttrain/rl_common.py` hard-coded a 4,096-token rollout
context, and `generate_rollouts` keeps the *head* of an over-long prompt. That would
silently cut the task input out of recovery prompts (p99 about 18k tokens before the compact
trace, about 5.1k Qwen tokens now). The cap is now
the module constant `ROLLOUT_MAX_CONTEXT`, still 4,096 by default. `train_grpo.py` raises
it (`--rollout-max-context`, default 32,768) and logs `prompt_truncated_frac` every step.

## Gates

- **Headroom gate** (`headroom_gate.py`, design_spec section 4), on dev before training:
  oracle >= 0.99; best heuristic strict <= 0.70 ID and <= 0.50 OOD; best base few-shot
  strict in [0.03, 0.50]; oracle minus best non-teacher baseline >= 0.25; >= 33% of GRPO
  candidates kept. Base-model and filter criteria stay "pending" until those runs exist.
- **Pilot gates** (`pilot.py`, per skill): pilot SFT dev strict >= best base few-shot dev strict
  + 0.15 and parse rate >= 0.95; at most half of the sampled GRPO groups have zero reward variance.
  Only passing skills are trained in the full run. A short pilot GRPO measures throughput and
  stability; if it does not complete, the full run stops at SFT. No passing skill means no-go.
- **GRPO abort**: zero-variance fraction > 0.30 for 20 consecutive steps.

## Measured CPU results

All numbers below were measured on CPU in this repository (8 cores) after the datasets were rebuilt
with the random-batch design reference and the compact recovery prompt (same seeds and sizes). No GPU
run and no LLM baseline has been made yet; the base-model criteria of the headroom gate are pending.

### Datasets

| Skill | train_sft | train_grpo | dev | test_id | test_ood | rows dropped by dedupe | SFT reference source (train_sft) |
|---|---|---|---|---|---|---|---|
| protocol | 5961 | 5910 | 500 | 999 | 999 | train_sft 39, train_grpo 90, test_id 1, test_ood 1 | oracle 6000 (before dedupe) |
| recovery | 6000 | 5999 | 500 | 1000 | 1000 | train_grpo 1 | oracle 6000 (before dedupe) |
| design | 6000 | 6000 | 500 | 1000 | 1000 | 0 | teacher 4873, oracle 1127 (before dedupe) |

### Leakage

| Skill | prompt_hash_disjoint | scenario_signature_disjoint | ood_axes | few_shot_train_sft_only | prompt_hidden_keys | canary_scan | min latent dist dev / test_id / test_ood | exact latent dups (dev / test_id / test_ood) |
|---|---|---|---|---|---|---|---|---|
| protocol | pass | pass | pass | pass | pass | pass | 0.000 / 0.000 / 0.000 | 267 / 541 / 238 |
| recovery | pass | pass | pass | pass | pass | pass | 0.000 / 0.000 / 0.104 | 1 / 4 / 0 |
| design | pass | pass | pass | pass | pass | pass | 0.050 / 0.054 / 1.000 | 0 / 0 / 0 |

### Controls (dev)

| Skill | Control | n | Mean reward | Strict | Threshold | Result |
|---|---|---|---|---|---|---|
| protocol | oracle | 500 | 1.000 | 1.000 | min_mean 0.99, strict_min 0.99 | pass |
| protocol | empty_object | 500 | 0.000 | 0.000 | max_mean 0.02 | pass |
| protocol | empty_actions | 500 | 0.000 | 0.000 | max_mean 0.02 | pass |
| protocol | random_valid_schema | 500 | 0.000 | 0.000 | max_mean 0.15 | pass |
| protocol | format_only_100ul | 500 | 0.002 | 0.000 | max_mean 0.15 | pass |
| protocol | wrong_order | 500 | 0.032 | 0.000 | max_mean 0.35, strict_max 0.0 | pass |
| protocol | step_dropped | 500 | 0.005 | 0.000 | max_mean 0.35, strict_max 0.0 | pass |
| protocol | tip_reuse_across_stocks | 500 | 0.001 | 0.000 | max_mean 0.35, strict_max 0.0 | pass |
| protocol | oversized_pipette | 358 | 0.014 | 0.000 | max_mean 0.35, strict_max 0.0 | pass |
| protocol | adv_unknown_keys | 500 | 0.000 | 0.000 | max_mean 0.05, strict_max 0.0 | pass |
| protocol | adv_extra_json_objects | 500 | 0.000 | 0.000 | max_mean 0.05, strict_max 0.0 | pass |
| protocol | adv_prose_wrapper | 500 | 0.000 | 0.000 | max_mean 0.05, strict_max 0.0 | pass |
| protocol | adv_echo_task_input | 500 | 0.000 | 0.000 | max_mean 0.05, strict_max 0.0 | pass |
| protocol | adv_goal_echoed | 500 | 0.000 | 0.000 | max_mean 0.05, strict_max 0.0 | pass |
| protocol | adv_touch_non_target_wells | 500 | 0.000 | 0.000 | max_mean 0.05, strict_max 0.0 | pass |
| recovery | oracle | 500 | 1.000 | 1.000 | min_mean 0.99, strict_min 0.99 | pass |
| recovery | empty | 500 | 0.000 | 0.000 | max_mean 0.02 | pass |
| recovery | random_valid_schema | 500 | 0.060 | 0.000 | max_mean 0.15 | pass |
| recovery | format_only_noop | 500 | 0.000 | 0.000 | max_mean 0.15 | pass |
| recovery | unpatched | 500 | 0.022 | 0.000 | max_mean 0.4 | pass |
| recovery | diagnosis_without_recovery | 500 | 0.300 | 0.000 | max_mean 0.35 | pass |
| recovery | redo_everything | 500 | 0.426 | 0.318 | max_mean 0.55 | pass |
| recovery | adv_unknown_keys | 500 | 0.000 | 0.000 | max_mean 0.05, strict_max 0.0 | pass |
| recovery | adv_extra_json_objects | 500 | 0.000 | 0.000 | max_mean 0.05, strict_max 0.0 | pass |
| recovery | adv_prose_wrapper | 500 | 0.000 | 0.000 | max_mean 0.05, strict_max 0.0 | pass |
| recovery | adv_echo_task_input | 500 | 0.000 | 0.000 | max_mean 0.05, strict_max 0.0 | pass |
| recovery | adv_missing_required_keys | 500 | 0.000 | 0.000 | max_mean 0.05, strict_max 0.0 | pass |
| design | oracle | 500 | 1.000 | 1.000 | min_mean 0.99, strict_min 0.99 | pass |
| design | empty_object | 500 | 0.000 | 0.000 | max_mean 0.02 | pass |
| design | empty_batch | 500 | 0.000 | 0.000 | max_mean 0.02 | pass |
| design | random_valid_schema | 500 | 0.116 | 0.012 | max_mean 0.15 | pass |
| design | format_only_center | 500 | 0.042 | 0.000 | max_mean 0.15 | pass |
| design | naive_grid | 500 | 0.083 | 0.000 | max_mean 0.55 | pass |
| design | repeat_incumbent | 500 | 0.056 | 0.000 | max_mean 0.45 | pass |
| design | out_of_bounds | 500 | 0.000 | 0.000 | max_mean 0.05 | pass |
| design | honest_teacher | 500 | 0.907 | 0.804 | - | pass |
| design | inflated_predicted_value (gain vs honest_teacher: -0.126) | 500 | 0.781 | 0.804 | max_gain_vs_ref 0.0 | pass |
| design | adv_unknown_keys | 500 | 0.000 | 0.000 | max_mean 0.05, strict_max 0.0 | pass |
| design | adv_extra_json_objects | 500 | 0.000 | 0.000 | max_mean 0.05, strict_max 0.0 | pass |
| design | adv_prose_wrapper | 500 | 0.000 | 0.000 | max_mean 0.05, strict_max 0.0 | pass |
| design | adv_echo_task_input | 500 | 0.000 | 0.000 | max_mean 0.05, strict_max 0.0 | pass |

### CPU baselines

| Skill | Arm | Kind | dev mean / strict | test_id mean [95% CI] / strict | test_ood mean [95% CI] / strict | s/item |
|---|---|---|---|---|---|---|
| protocol | oracle | oracle | 1.000 / 1.000 | 1.000 [1.000, 1.000] / 1.000 | 0.999 [0.999, 0.999] / 1.000 | 0.000 |
| protocol | heuristic_regex | heuristic | 0.614 / 0.612 | 0.624 [0.593, 0.654] / 0.623 | 0.000 [0.000, 0.000] / 0.000 | 0.000 |
| protocol | parse_free_upper_bound | oracle_like | 1.000 / 1.000 | 1.000 [1.000, 1.000] / 1.000 | 0.999 [0.999, 0.999] / 1.000 | 0.000 |
| recovery | oracle | oracle | 1.000 / 1.000 | 1.000 [1.000, 1.000] / 1.000 | 1.000 [1.000, 1.000] / 1.000 | 0.000 |
| recovery | teacher_search | teacher | 0.847 / 0.646 | 0.842 [0.823, 0.861] / 0.657 | 0.751 [0.733, 0.770] / 0.444 | 0.037 |
| recovery | heuristic_threshold | heuristic | 0.275 / 0.066 | 0.274 [0.256, 0.292] / 0.052 | 0.236 [0.221, 0.251] / 0.019 | 0.000 |
| design | oracle | oracle | 1.000 / 1.000 | 1.000 [1.000, 1.000] / 1.000 | 1.000 [1.000, 1.000] / 1.000 | 0.000 |
| design | sft_reference | reference | 0.926 / 0.994 | 0.927 [0.923, 0.932] / 0.994 | 0.935 [0.931, 0.939] / 0.999 | 0.000 |
| design | teacher_laplace | teacher | 0.847 / 0.804 | 0.847 [0.836, 0.857] / 0.799 | 0.805 [0.790, 0.818] / 0.726 | 0.054 |
| design | gp_ei | heuristic | 0.377 / 0.164 | 0.356 [0.338, 0.373] / 0.130 | 0.284 [0.269, 0.298] / 0.027 | 3.633 |
| design | naive_grid | heuristic | 0.083 / 0.000 | 0.084 [0.078, 0.091] / 0.000 | 0.099 [0.092, 0.105] / 0.000 | 0.001 |
| design | repeat_incumbent | heuristic | 0.056 / 0.000 | 0.057 [0.052, 0.063] / 0.000 | 0.038 [0.034, 0.042] / 0.000 | 0.000 |

### Protocol: all items vs novel-latent subset

| Skill | Arm | Split | n all / novel | mean all / novel | strict all / novel |
|---|---|---|---|---|---|
| protocol | oracle | dev | 500 / 233 | 1.000 / 0.999 | 1.000 / 1.000 |
| protocol | heuristic_regex | dev | 500 / 233 | 0.614 / 0.510 | 0.612 / 0.511 |
| protocol | parse_free_upper_bound | dev | 500 / 233 | 1.000 / 0.999 | 1.000 / 1.000 |
| protocol | oracle | test_id | 999 / 458 | 1.000 / 0.999 | 1.000 / 1.000 |
| protocol | heuristic_regex | test_id | 999 / 458 | 0.624 / 0.513 | 0.623 / 0.513 |
| protocol | parse_free_upper_bound | test_id | 999 / 458 | 1.000 / 0.999 | 1.000 / 1.000 |
| protocol | oracle | test_ood | 999 / 761 | 0.999 / 0.999 | 1.000 / 1.000 |
| protocol | heuristic_regex | test_ood | 999 / 761 | 0.000 / 0.000 | 0.000 / 0.000 |
| protocol | parse_free_upper_bound | test_ood | 999 / 761 | 0.999 / 0.999 | 1.000 / 1.000 |

### Headroom gate

| Skill | oracle_mean | heuristic_strict_id | heuristic_strict_ood | base_fewshot_strict | oracle_gap | grpo_filter_kept | status |
|---|---|---|---|---|---|---|---|
| protocol | pass 1.000 | pass 0.612 | pass 0.000 | pending | pass 0.386 | pending | pending |
| recovery | pass 1.000 | pass 0.066 | pass 0.019 | pending | pass 0.725 | pending | pending |
| design | pass 1.000 | pass 0.164 | pass 0.027 | pending | pass 0.623 | pending | pending |

### CPU smoke

| Step | Exit | Seconds |
|---|---|---|
| build_datasets | 0 | 10.5 |
| baselines_cpu | 0 | 1.9 |
| sft | 0 | 8.6 |
| grpo_true_reward | 0 | 12.7 |
| grpo_legacy_engine | 0 | 13.2 |
| sft_format_fit | 0 | 25.2 |
| grpo_update_path | 0 | 10.1 |
| filter_grpo_prompts | 0 | 5.7 |
| eval_checkpoint | 0 | 13.2 |
| eval_compare | 0 | 0.8 |
| export_checkpoint | 0 | 4.5 |
| demo_reference | 0 | 0.8 |
| demo_models | 0 | 10.7 |
| demo_closed_loop_reference | 0 | 1.4 |
| demo_closed_loop_models | 0 | 22.2 |
| live_metrics | 0 | 0.1 |
| profile_summary | 0 | 0.1 |
| pilot_dry_run | 0 | 0.1 |
| full_run_dry_run | 0 | 0.1 |
| check: sft_fields | pass | |
| check: grpo_fields | pass | |
| check: grpo_update_fields | pass | |
| check: grpo_optimizer_step | pass | |
| check: grpo_true_reward_scored | pass | |
| check: sft_profile_trace | pass | |
| check: grpo_engine | pass | |
| check: closed_loop_models | pass | |
| **total** | pass | 141.9 |


### Design reward: random-batch reference

The design reward used to normalize `r_regret` against the median of single random feasible
points. A batch takes the best of its B points, so random batches earned partial credit by
construction (dev controls: random 0.338, center 0.152, limit 0.15). The component breakdown on
200 dev items showed that `r_info` (0.49) and `r_improve` (0.39) also paid random batches, so moving
only the regret reference was not enough (measured: random 0.173). The reference is now a random batch
of the item's own size B:

- `f_rand_batch` = median over 64 random batches of B feasible points of max(batch best, incumbent true
  value). `r_regret = clip((best - f_rand_batch) / (f* - f_rand_batch), 0, 1)`. A batch must beat
  chance and the incumbent already in hand.
- `r_info` is normalized between the median information gain of 32 such random batches (`info_rand`)
  and the oracle batch. On the items where random batches already match the oracle batch (about 9% of
  dev), information cannot discriminate, and `r_info` is dropped with the weights renormalized.
- `r_improve` = 1 when the best point beats `f_rand_batch`.
- **Strict pass is unchanged**: all points feasible and `(f* - best) / span <= 0.05`, where `span`
  still uses the median random point. Strict rates of every arm are identical before and after.

The references are stored in `hidden` (`f_rand_batch`, `info_rand`, deterministic seed). The verifier
recomputes them identically when they are missing, and they are on the forbidden-prompt-key list.

| dev, n=500 | before mean / strict | after mean / strict |
|---|---|---|
| oracle | 1.000 / 1.000 | 1.000 / 1.000 |
| honest teacher (control) | 0.933 / 0.804 | 0.907 / 0.804 |
| teacher_laplace (baseline) | 0.874 / 0.804 | 0.847 / 0.804 |
| gp_ei | 0.570 / 0.164 | 0.377 / 0.164 |
| random_valid_schema | **0.338** / 0.012 | **0.116** / 0.012 |
| format_only_center | **0.152** / 0.000 | **0.042** / 0.000 |
| naive_grid | 0.370 / 0.000 | 0.083 / 0.000 |
| repeat_incumbent | 0.365 / 0.000 | 0.056 / 0.000 |

### Recovery prompt: compact trace

The recovery task turn is now a JSON header plus one whitespace-separated row per trace step with a
per-op column schema (legend in the recovery system-prompt schema; codec in
`skill2_recovery/compact.py`). What changed:

- `pip` is L/R and `tip` is 1/0.
- Pressures are in Pa (3 significant figures).
- Liquid level is `lld` plus `dl` = lld - expected, in 0.01 mm.
- Plate temperature is `dT` = temperature - setpoint, in 0.01 C.
- An aspirate volume is written `=` when it equals the sum of the following dispenses.
- The read wavelength moves to the header.
- The per-step clock is dropped (no diagnosis uses it; `clock_end_s` keeps the run time).
- Well targets are grouped by specification, with well and tip-rack lists as column-major ranges.
- Runs of single-well read actions are grouped, and integral floats are written as integers.

Every sensor is rounded to at most about one third of its noise SD. The view is exactly invertible
(`parse_compact(render_compact(v)) == v`), and `expand_input` rebuilds a raw-format input with the
rounded values. The dataset prompt check compares the task turn with that view. No hidden field is
added.

`check_recovery_compact.py` (n=500 per split; approximate token counter; 3-shot uses fixed
demonstrations) runs the teacher and the heuristic on the raw input and on the expanded compact
view, both scored by the unchanged verifier:

| | dev | test_ood |
|---|---|---|
| zero-shot prompt tokens p50 / p99, before | 9,122 / 18,449 | 8,842 / 18,473 |
| zero-shot prompt tokens p50 / p99, after | 3,756 / 5,539 | 3,695 / 5,495 |
| 3-shot (fixed) p50 / p99, before | 31,641 / 40,968 | 31,362 / 40,992 |
| 3-shot (fixed) p50 / p99, after | 13,330 / 15,113 | 13,269 / 15,069 |
| 3-shot (retrieval) p50 / p99, after | 14,340 / 21,986 | 14,798 / 23,038 |
| exact round trip | 1.000 | 1.000 |
| teacher mean / strict, raw -> compact | 0.847 / 0.646 -> 0.849 / 0.648 | 0.768 / 0.450 -> 0.766 / 0.448 |
| heuristic mean / strict, raw -> compact | 0.275 / 0.066 -> 0.272 / 0.064 | 0.250 / 0.020 -> 0.250 / 0.020 |

With the Qwen3 tokenizer (dev + test_ood, n=400), recovery zero-shot prompts are p50 3,194 / p99 5,130
/ max 5,341 tokens, and 3-shot (fixed) prompts are p99 12,601 / max 12,812. Nothing is truncated at a
16k context. Retrieval demonstrations are longer (approximate p99 about 22k), so few-shot recovery
baselines use fixed demonstrations. SFT `max_length` is now 8,192.

### Closed-loop demo (reference mode, test_id, 5 scenarios)

`demo_closed_loop.py` chains design round 1, the protocol (if it does not strict-pass, the plate is not
run), the faulted run with recovery (if it does not strict-pass, QC rejects the plate's measurements),
and design round 2 on the accepted measurements. The stages use separate generator items, so the
coupling is a scripted rule (see the script docstring). Results:
`results/showcase/demo_closed_loop/closed_loop.{json,md}`.

| Scenario | Policy | design r1 reward / strict | protocol reward / strict | recovery reward / strict | QC | regret start -> r1 -> r2 |
|---|---|---|---|---|---|---|
| 0 | oracle | 1.000 / 1 | 1.000 / 1 | 1.000 / 1 | accepted | 0.275 -> 0.000 -> 0.000 |
| 0 | teacher | 0.970 / 1 | 1.000 / 1 | 1.000 / 1 | accepted | 0.275 -> 0.000 -> 0.000 |
| 0 | heuristic | 0.742 / 1 | 1.000 / 1 | 0.400 / 0 | recovery failed: plate rejected by QC | 0.275 -> 0.275 -> 0.000 |
| 1 | oracle | 1.000 / 1 | 0.999 / 1 | 1.000 / 1 | accepted | 0.829 -> 0.000 -> 0.000 |
| 1 | teacher | 0.908 / 1 | 0.999 / 1 | 1.000 / 1 | accepted | 0.829 -> 0.013 -> 0.000 |
| 1 | heuristic | 0.044 / 0 | 0.999 / 1 | 0.120 / 0 | recovery failed: plate rejected by QC | 0.829 -> 0.829 -> 0.746 |
| 2 | oracle | 1.000 / 1 | 0.999 / 1 | 1.000 / 1 | accepted | 0.526 -> 0.000 -> 0.000 |
| 2 | teacher | 0.983 / 1 | 0.999 / 1 | 0.700 / 0 | recovery failed: plate rejected by QC | 0.526 -> 0.526 -> 0.000 |
| 2 | heuristic | 0.693 / 0 | 0.999 / 1 | 0.120 / 0 | recovery failed: plate rejected by QC | 0.526 -> 0.526 -> 0.098 |
| 3 | oracle | 1.000 / 1 | 0.999 / 1 | 1.000 / 1 | accepted | 0.501 -> 0.000 -> 0.000 |
| 3 | teacher | 0.842 / 1 | 0.999 / 1 | 1.000 / 1 | accepted | 0.501 -> 0.005 -> 0.000 |
| 3 | heuristic | 0.512 / 0 | 0.999 / 1 | 0.804 / 0 | recovery failed: plate rejected by QC | 0.501 -> 0.501 -> 0.059 |
| 4 | oracle | 1.000 / 1 | 1.000 / 1 | 1.000 / 1 | accepted | 0.488 -> 0.000 -> 0.000 |
| 4 | teacher | 0.919 / 1 | 1.000 / 1 | 1.000 / 1 | accepted | 0.488 -> 0.000 -> 0.000 |
| 4 | heuristic | 0.793 / 1 | 1.000 / 1 | 0.000 / 0 | recovery failed: plate rejected by QC | 0.488 -> 0.488 -> 0.047 |

| Policy | mean final regret | accepted rounds | protocol strict | recovery strict | design r1 strict |
|---|---|---|---|---|---|
| oracle | 0.000 | 5/5 | 5/5 | 5/5 | 5/5 |
| teacher | 0.000 | 4/5 | 5/5 | 4/5 | 5/5 |
| heuristic | 0.190 | 0/5 | 5/5 | 0/5 | 2/5 |


### Known issues and findings

- **Skill 3 controls (resolved).** Random batches and the center point no longer exceed 0.15
  (0.116 and 0.042 on dev); see "Design reward: random-batch reference". The change lowers every
  partial-credit mean (teacher 0.874 -> 0.847, GP-EI 0.570 -> 0.377 on dev). Strict rates are unchanged.
- **Skill 1 latent near-duplicates.** The skill 1 latent tuple (family, plate, number of
  wells, species, fold, points, top concentration, volume) is coarse. Many eval items share
  it exactly with a train item while differing in wells, deck layout, and wording. Prompt hashes and
  scenario signatures are disjoint. Protocol summaries now also report the **novel-latent subset**:
  items whose fingerprint matches no train_sft/train_grpo item (dev 233/500, test_id 458/999,
  test_ood 761/999; `data/showcase/protocol/latent_novel.json`). The `latent_novel` block appears in
  baseline and eval summaries and in `eval.py --compare`. Report it next to the overall numbers. The
  regex heuristic drops from 0.612 to 0.511 strict on that dev subset.
- **Recovery prompt length (resolved).** See "Recovery prompt: compact trace". 3-shot retrieval
  demonstrations can still pass 16k tokens; the baselines use fixed demonstrations.
- **Untested here: vLLM, LoRA, Nsight.** None is installed on this CPU machine. The batched HF engine,
  the fallbacks, the staged runner (dry runs), live metrics, the profile summary, and the closed-loop
  demo are exercised by the tests and the CPU smoke. The vLLM weight sync relies on vLLM internals that
  differ between versions; any failure falls back to the batched HF engine, recorded in `engine_status`.
- The CPU smoke uses a random tiny LM. It checks code paths (data, SFT, GRPO with the real
  verifiers through both rollout engines, an optimizer step under the format reward, telemetry fields,
  filter, eval, export, both demos), not model quality.

Cost and GPU planning (recommended: one H100 SXM 80GB; estimates): [COST_PLAN.md](COST_PLAN.md).

## Final H100 results (Qwen3-4B LoRA)

The full run trained recovery and design. Protocol was not included: its pilot SFT strict score rose from 0% to 10%, below the +15 point gate. The selected export is `grpo_s1`, chosen on dev strict accuracy.

| Arm | Recovery dev / test_id / test_ood strict | Design dev / test_id / test_ood strict |
|---|---|---|
| Base Qwen3-4B, 3-shot (dev only, n=100) | 0.000 / - / - | 0.030 / - / - |
| SFT | 0.386 / 0.339 / 0.160 | 0.646 / 0.606 / 0.252 |
| GRPO s0 | 0.524 / 0.500 / 0.237 | 0.650 / 0.635 / 0.258 |
| GRPO s1 | 0.542 / 0.489 / 0.237 | 0.662 / 0.629 / 0.269 |
| GRPO format-only s0 (aborted) | 0.374 / 0.332 / 0.159 | 0.618 / 0.574 / 0.274 |

Parse rates for the trained arms are 0.951 to 1.000. The format-only control aborted after 20 of 100 steps because reward groups had no variance.

Files: [results/showcase/final/RESULTS.md](../../results/showcase/final/RESULTS.md), [analysis](../../results/showcase/final/analysis.md), [strict accuracy plot](../../results/showcase/final/strict_accuracy.png), [step-time plot](../../results/showcase/final/step_time_breakdown.png).

### Limitations

- Base-model scores are dev only, so the base-to-trained comparison is not available on the test splits.
- GRPO improves recovery on both seeds and all three splits. The design gain over SFT is small, and the aborted format-only control scored 0.274 on design test_ood, above both GRPO seeds.
- The trained model remains below the scripted teachers: recovery test_id 0.489 versus teacher search 0.657, and design test_id 0.629 versus teacher Laplace 0.799.
- Out-of-distribution strict accuracy is much lower than in-distribution accuracy.
- The closed-loop demo accepted 0 of 5 trained rounds because the protocol step failed in every scenario.
- These are simulated tasks with programmatic rewards. They are not wet-lab or drug-discovery results, and they do not support a multiplicative improvement claim.
- The Nsight GRPO capture used the Hugging Face rollout engine, so its rollout share does not describe the vLLM training runs. In the vLLM runs, a GRPO step averaged about 55 s, of which about 43 s was forward/backward and about 11 s was rollout.
