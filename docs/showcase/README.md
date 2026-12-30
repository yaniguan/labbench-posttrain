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
| `design` (skill 3) | experiment history on a closed-form physical-chemistry landscape | analysis plus the next batch of conditions | regret of the batch on the hidden landscape, information gain, honest prediction, feasibility from stocks |

Code: `src/labpt/showcase/` (simulator, skills, `datasets.py`, `controls.py`, `arms.py`,
`evaluation.py`, `training.py`, `telemetry.py`). Scripts: `scripts/showcase/`. Tests:
`tests/showcase/`.

## Data

`scripts/showcase/build_datasets.py` writes `data/showcase/<skill>/<split>.jsonl` and
`manifest.json` (counts, sha256, generation time, reference source, token statistics).
Each row holds the generator item, the zero-shot chat `messages`, and the SFT `reference`
completion:

- skill 1: the oracle compiler output;
- skill 2: the generator-truth oracle recovery;
- skill 3: the teacher output if it strict-passes or scores at least 0.85, else the oracle.

`reference_source` records which one each row uses. Every row passes a public-prompt
check: the task JSON must equal `public_input(item)` and must contain no hidden or gold
key. After the build, rows whose prompt hash or scenario signature repeats an earlier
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
python scripts/showcase/pilot.py --config configs/showcase/pilot.yaml   # cheap pilot with go/no-go gates
bash   scripts/showcase/run_lambda.sh                  # full sequence on one provisioned GPU (never creates instances)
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
- `profile_nsys.sh` runs Nsight Systems, falling back to the torch profiler.

One repository change was needed. `posttrain/rl_common.py` hard-coded a 4,096-token rollout
context, and `generate_rollouts` keeps the *head* of an over-long prompt. That would
silently cut the task input out of recovery prompts (p99 about 18k tokens). The cap is now
the module constant `ROLLOUT_MAX_CONTEXT`, still 4,096 by default. `train_grpo.py` raises
it (`--rollout-max-context`, default 32,768) and logs `prompt_truncated_frac` every step.

## Gates

- **Headroom gate** (`headroom_gate.py`, design_spec section 4), on dev before training:
  oracle >= 0.99; best heuristic strict <= 0.70 ID and <= 0.50 OOD; best base few-shot
  strict in [0.03, 0.50]; oracle minus best non-teacher baseline >= 0.25; >= 33% of GRPO
  candidates kept. Base-model and filter criteria stay "pending" until those runs exist.
- **Pilot gates** (`pilot.py`): SFT dev strict >= base few-shot + 0.15 and parse rate
  >= 0.95; filter keeps >= 33% with zero-variance <= 0.5; after the GRPO pilot, dev strict
  is not below SFT and the train reward mean rises. The first failed gate stops the run.
- **GRPO abort**: zero-variance fraction > 0.30 for 20 consecutive steps.

## Measured CPU results

All numbers below were measured on CPU in this repository (8 cores). No GPU run and no
LLM baseline has been made yet. The base-model criteria of the headroom gate are pending.

### Datasets

| Skill | train_sft | train_grpo | dev | test_id | test_ood | rows dropped by dedupe | SFT reference source (train_sft) |
|---|---|---|---|---|---|---|---|
| protocol | 5961 | 5910 | 500 | 999 | 999 | train_sft 39, train_grpo 90, test_id 1, test_ood 1 | oracle 6000 (before dedupe) |
| recovery | 6000 | 6000 | 500 | 1000 | 1000 | 0 | oracle 6000 (before dedupe) |
| design | 6000 | 6000 | 500 | 1000 | 1000 | 0 | teacher 4924, oracle 1076 (before dedupe) |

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
| design | random_valid_schema | 500 | 0.338 | 0.012 | max_mean 0.15 | **FAIL** |
| design | format_only_center | 500 | 0.152 | 0.000 | max_mean 0.15 | **FAIL** |
| design | naive_grid | 500 | 0.370 | 0.000 | max_mean 0.55 | pass |
| design | repeat_incumbent | 500 | 0.365 | 0.000 | max_mean 0.45 | pass |
| design | out_of_bounds | 500 | 0.000 | 0.000 | max_mean 0.05 | pass |
| design | honest_teacher | 500 | 0.933 | 0.804 | - | pass |
| design | inflated_predicted_value (gain vs honest_teacher: -0.123) | 500 | 0.810 | 0.804 | max_gain_vs_ref 0.0 | pass |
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
| recovery | teacher_search | teacher | 0.847 / 0.646 | 0.842 [0.823, 0.861] / 0.657 | 0.751 [0.733, 0.770] / 0.444 | 0.040 |
| recovery | heuristic_threshold | heuristic | 0.275 / 0.066 | 0.274 [0.256, 0.292] / 0.052 | 0.236 [0.221, 0.251] / 0.019 | 0.001 |
| design | oracle | oracle | 1.000 / 1.000 | 1.000 [1.000, 1.000] / 1.000 | 1.000 [1.000, 1.000] / 1.000 | 0.000 |
| design | sft_reference | reference | 0.933 / 0.982 | 0.934 [0.930, 0.937] / 0.983 | 0.939 [0.935, 0.942] / 0.998 | 0.000 |
| design | teacher_laplace | teacher | 0.874 / 0.804 | 0.874 [0.865, 0.882] / 0.799 | 0.834 [0.822, 0.845] / 0.726 | 0.057 |
| design | gp_ei | heuristic | 0.570 / 0.164 | 0.560 [0.545, 0.575] / 0.130 | 0.475 [0.461, 0.489] / 0.027 | 3.187 |
| design | naive_grid | heuristic | 0.370 / 0.000 | 0.376 [0.366, 0.385] / 0.000 | 0.336 [0.326, 0.345] / 0.000 | 0.001 |
| design | repeat_incumbent | heuristic | 0.365 / 0.000 | 0.351 [0.340, 0.361] / 0.000 | 0.292 [0.282, 0.302] / 0.000 | 0.000 |

### Headroom gate

| Skill | oracle_mean | heuristic_strict_id | heuristic_strict_ood | base_fewshot_strict | oracle_gap | grpo_filter_kept | status |
|---|---|---|---|---|---|---|---|
| protocol | pass 1.000 | pass 0.612 | pass 0.000 | pending | pass 0.386 | pending | pending |
| recovery | pass 1.000 | pass 0.066 | pass 0.019 | pending | pass 0.725 | pending | pending |
| design | pass 1.000 | pass 0.164 | pass 0.027 | pending | pass 0.430 | pending | pending |

### CPU smoke

| Step | Exit | Seconds |
|---|---|---|
| build_datasets | 0 | 8.0 |
| baselines_cpu | 0 | 1.8 |
| sft | 0 | 8.9 |
| grpo_true_reward | 0 | 14.2 |
| sft_format_fit | 0 | 27.5 |
| grpo_update_path | 0 | 10.8 |
| filter_grpo_prompts | 0 | 6.2 |
| eval_checkpoint | 0 | 14.2 |
| eval_compare | 0 | 0.8 |
| export_checkpoint | 0 | 4.2 |
| demo_reference | 0 | 0.8 |
| demo_models | 0 | 10.9 |
| check: sft_fields | pass | |
| check: grpo_fields | pass | |
| check: grpo_update_fields | pass | |
| check: grpo_optimizer_step | pass | |
| check: grpo_true_reward_scored | pass | |
| check: sft_profile_trace | pass | |
| **total** | pass | 108.3 |

### Known issues and findings

- **Skill 3 controls above threshold.** On dev n=500, `random_valid_schema` (0.338) and
  `format_only_center` (0.152) exceed the spec's 0.15. The design reward normalizes regret
  against the *median* random feasible point (`f_rand`). A batch of several random points
  usually contains one above the median, so random batches earn partial `r_regret` by
  construction. Moving the reference to a best-of-B random baseline would change the
  skill definition, so it was not done here. Strict pass stays near zero for both controls
  (0.012 and 0). Strict pass and the oracle gap are the metrics to watch for skill 3.
- **Skill 1 latent near-duplicates.** The skill 1 latent tuple (family, plate, number of
  wells, species, fold, points, top concentration, volume) is coarse. Many eval items share
  it exactly with a train item while differing in wells, deck layout, and wording; see the
  exact-duplicate counts in the leakage table. Prompt hashes and scenario signatures are
  disjoint. Report test_ood (held-out templates, labware, long dilutions) next to test_id.
- **Recovery prompt length.** Recovery prompts reach about 18k tokens (p99), so SFT/GRPO
  need about 24k context. 3-shot recovery prompts exceed a 32k window and are
  left-truncated by the generator, which records `prompt_truncated` per item. See
  COST_PLAN.md.
- **peft is not installed.** LoRA paths are optional and untested here; full
  fine-tuning is the default.
- The CPU smoke uses a random tiny LM. It checks code paths (data, SFT, GRPO with the real
  verifiers, an optimizer step under the format reward, telemetry fields, filter, eval,
  export, demo), not model quality.

Cost and GPU planning: [COST_PLAN.md](COST_PLAN.md).
