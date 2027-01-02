# LabDojo integration (replay-verified RLVR and verified SFT data)

This repo can train against [LabDojo](https://github.com/LabDojo/LabDojo), a local wet-lab
simulator, through an optional bridge. LabDojo is an **external dependency**. No LabDojo
source, task files, data or 3D assets are vendored, copied or redistributed by this repo.

## License note (read first)

- LabDojo software is licensed under **PolyForm Noncommercial 1.0.0**.
- LabDojo documentation and 3D assets are licensed under **CC BY-NC 4.0**.
- This integration is therefore for **noncommercial research only**. Anyone who installs
  LabDojo through it accepts LabDojo's licenses directly from the LabDojo repository.
- Generated demonstrations and sealed records contain LabDojo task instructions. They are
  written under gitignored `outputs/` and are not committed. The only committed artifact
  is `results/labdojo/cpu_smoke_summary.json`, which holds measured counts and timings.

The MIT license of this repo covers this repo's own code only, not LabDojo.

## Pin

| field | value |
|---|---|
| version | `0.3.0` (tag `v0.3.0`) |
| commit | `840ac363757a082421c2ea2e1c584ecc3aaf1286` |
| Python | LabDojo requires `>=3.11`; it has no runtime dependencies |

`posttrain.labdojo_bridge` refuses any LabDojo whose `__version__` is not `0.3.0`, and
`labdojo_status()` reports the detected commit (from `git rev-parse` for a checkout, or
from pip's `direct_url.json` for a git install) and whether it matches the pin.

## Install

Either point the bridge at a checkout:

```bash
git clone https://github.com/LabDojo/LabDojo && git -C LabDojo checkout 840ac363757a082421c2ea2e1c584ecc3aaf1286
export LABDOJO_ROOT=$PWD/LabDojo
```

or install the pinned git URL through the optional extra (pip resolves it; checked with
`uv pip install --dry-run -e '.[labdojo]'`, and the same URL was installed into a scratch
directory and run):

```bash
pip install -e '.[labdojo]'
# equivalent: pip install "labdojo @ git+https://github.com/LabDojo/LabDojo@840ac363757a082421c2ea2e1c584ecc3aaf1286"
```

`LABDOJO_ROOT` wins over an installed copy. LabDojo is imported lazily: `import
posttrain.labdojo_bridge` and `import labrl` work without it, and the LabDojo tests skip
with the install command as the reason.

## What is in this repo

| file | role |
|---|---|
| `posttrain/labdojo_bridge.py` | locate LabDojo, enumerate tasks, text episodes, verified reward, GRPO prompts, demonstrations to SFT JSONL |
| `src/labrl/envs/labdojo_env.py` | `LabDojoEnv`, registered in the `labrl` env registry as `labdojo` |
| `posttrain/replay_seal.py` | this repo's own seal-and-replay utility (independent of LabDojo, see below) |
| `posttrain/trajectory_rlvr.py` | `make_replay_verified_trajectory_reward_fn`, the seal utility applied to the trajectory RLVR reward |
| `scripts/labdojo_smoke.py` | CPU smoke: demos, re-verification, tamper check, SFT, GRPO, profiling |
| `tests/test_labdojo_bridge.py`, `tests/test_replay_seal.py` | CPU tests |

### Text episodes

`LabDojoTextEpisode(task, seed)` wraps `labdojo.train.TrainEnv`:

- The first user message is built from the public view only: the task instructions, then
  one JSON line `{"limits", "parameters", "task"}`, then a reply contract (one JSON object per
  turn, `{"action": {...}}` or `{"submit": {...}}`). No seed, answer or grader state.
- `step_text(text)` parses the reply strictly (`parse_decision`: the whole reply, optionally in
  a json code fence, must be one object with exactly one of `action`, `submit`, `stage`). An
  unparseable reply is still sent to TrainEnv, which records it as an invalid decision that
  spends a turn, as LabDojo does.
- After each non-final step, a user message carries the LabDojo receipt and the remaining
  budget. Wall-clock time is left out so the history replays byte for byte.
- `finish()` returns LabDojo's sealed record (with its SHA-256).

Only `lang="en"` is used. Seeds must be in LabDojo's `dev` or `public` split
(`theta.split_of`); `check_seed` fails early otherwise, and `training_seeds(n)` lists valid ones.

### Replay-verified reward

`LabDojoVerifiedReward` is the only scoring path, and it scores only through
`labdojo.train.verify_reward(record, spec)`, which replays the sealed trial and returns a
binary reward. Any exception from `verify_reward` (tampered digest, edited action, edited
outcome, record for another seed, malformed record) gives reward 0 and increments
`counts["rejected"]` with the reason.

For GRPO, `build_grpo_prompts(tasks, seeds)` runs LabDojo's reference policy, keeps only
episodes that verify as a pass, and emits one prompt per episode at the **final decision
point**: the reference history up to its last decision. The reward call:

1. replays the recorded prefix decisions in a fresh TrainEnv,
2. checks the replayed history renders to the same prompt (text and `prompt_sha256`); a
   mismatch scores 0 and is counted as `prompt_mismatch`,
3. steps the model completion, seals the episode, and returns `verify_reward(...)["reward"]`.

The same object plugs into:

- `posttrain.grpo.train_grpo(prompts, LabDojoVerifiedReward(), ...)` (repo GRPO loop),
- TRL `GRPOTrainer(reward_funcs=[LabDojoVerifiedReward().trl_reward_func()])`, with the dataset
  columns `labdojo_task`, `seed`, `prefix_json`, `max_turns`, `prompt_sha256` (not run here),
- `labrl.envs.make_verifiable_env("labdojo", tasks=[...], seeds=[...])`.

Intermediate decisions are not GRPO prompts in this version: a non-final completion would end
the episode as `no_submission` with reward 0.

### Verified demonstrations and SFT data

`generate_demonstrations(out_dir, tasks=None, seeds=(0, 1, 2, 3), dispatch_teacher_scenarios=0)` writes:

- `sft.jsonl`: one row per assistant turn, in this repo's SFT layout
  (`task` = `labdojo_<task>`, `prompt` = chat messages so far, `answer` = the decision JSON,
  plus `id`, `source`, `meta`). Only episodes that `verify_reward` grades as a pass are used.
- `records.jsonl`: the sealed LabDojo records behind the reference rows.
- `manifest.json`: LabDojo status (version, commit), per-task counts (`episodes`, `verified`,
  `rejected`, `passed`, `failed`, `rows`), totals, and SHA-256 digests of both JSONL files.

Two sources are supported, both LabDojo's own policies:

- `labdojo_reference`: the task's built-in `reference(view)` through `labdojo.train.rollout.example_policy`, for every shipped task.
- `labdojo_dispatch_teachers` (dispatch only): `labdojo.train.demonstrations.generate` with
  LabDojo's scripted teachers and selection, re-checked with `verify_data`, then converted. These
  rows keep LabDojo's own dispatch prompt wording, which differs from the bridge prompt.

`verify_demonstrations(out_dir)` re-verifies every record with `verify_reward`, checks both
file digests, and rebuilds the reference rows by replaying the recorded decisions; any edit
to `sft.jsonl` is rejected.

`to_posttrain_examples(rows)` renders the chat as `role: content` lines ending in
`assistant: ` (the layout of the tiny model chat template) for `posttrain.sft.train_sft`.
The rows also have the `task` / `prompt` / `answer` fields read by `scripts/train_sft.py`
(the TRL GPU script); that script was **not run** with LabDojo data here.

## Scope: shipped tasks only

Tasks are enumerated at runtime by `shipped_tasks()`: candidates are the folders under
`labdojo/train/tasks/` and `labdojo.evalkit.task.EXAMPLES`, and a candidate is kept only if
`TrainEnv.reset` accepts it. With the pinned commit this gives:

| task | source in LabDojo | reference decisions (seed 0) |
|---|---|---|
| `dispatch` | `labdojo/train/tasks/dispatch` (the only built-in training task) | 2 |
| `colorimeter` | evalkit example | 3 |
| `queue` | evalkit example | 7 |
| `balance` | evalkit example | 2 |
| `reader` | evalkit example | 3 |

These are small synthetic tutorial tasks. No other LabDojo stations, workcells or visual
environments are wired in, and nothing here claims results on them.

## Commands

```bash
export LABDOJO_ROOT=/path/to/LabDojo          # or pip install -e '.[labdojo]'

# Tests (LabDojo tests skip if LabDojo is missing)
.venv/bin/python -m pytest -q tests/test_labdojo_bridge.py tests/test_replay_seal.py

# CPU smoke: demos -> re-verify -> tamper check -> SFT -> GRPO, with profiling
.venv/bin/python scripts/labdojo_smoke.py --out outputs/labdojo/smoke \
    --summary results/labdojo/cpu_smoke_summary.json

# Python API
python - <<'EOF'
from posttrain import labdojo_bridge as lb
print(lb.labdojo_status(), lb.shipped_tasks())
lb.generate_demonstrations("outputs/labdojo/demos", seeds=lb.training_seeds(8), dispatch_teacher_scenarios=32)
print(lb.verify_demonstrations("outputs/labdojo/demos"))
EOF
```

The smoke writes per-step profiles with `labpt.profiling.StepTimer` to
`outputs/labdojo/smoke/{sft,grpo}/profile/` (`steps.jsonl`, `summary.json`, a torch profiler
`trace.json` and `top_ops.txt`).

## Measured CPU smoke

Run on 2026-12-28 with `scripts/labdojo_smoke.py` defaults, on CPU (no CUDA, 4 torch threads,
Python 3.12.16, torch 2.16.0+cu132, LabDojo 0.3.0 at the pinned commit via `LABDOJO_ROOT`).
Model: `posttrain.tiny.build_tiny_lm` (random 1-layer GPT-2, 32-dim, byte tokenizer) with
a 4096-token context. Full numbers: `results/labdojo/cpu_smoke_summary.json`. End-to-end wall time
was 31 s.

**This is a code check, not a model result.** The GRPO prompts use the same seeds as the SFT
demonstrations, so any reward is memorization by a tiny model.

Demonstrations (seeds 0 and 1, all 5 shipped tasks):

| | count |
|---|---|
| reference episodes / verified / passed / rejected | 10 / 10 / 10 / 0 |
| SFT rows from reference episodes | 33 (dispatch 4, colorimeter 6, queue 13, balance 4, reader 6) |
| SFT rows from LabDojo dispatch teachers (8 scenarios: 32 verified, 8 selected) | 16 |
| total SFT rows | 49 |
| re-verification (records / rows rebuilt) | 10 / 33, generation 1.09 s, re-verification 0.55 s |
| tamper check: edited outcome or last action on each record | 20 tampered, 20 rejected |

SFT (`posttrain.sft.train_sft`, 300 steps, batch 2, lr 3e-3):

| metric | value |
|---|---|
| loss, step 0 to step 299 | 5.5575 to 0.1332 |
| mean step time (steps 1 to 299) | 0.0544 s |
| breakdown: policy forward with grad / other (data, backward, optimizer) | 0.0242 s / 0.0301 s |
| throughput | 52.1 sequences/s, 97,929 trained tokens/s |
| peak CPU RSS | 1063.5 MB |
| GPU memory fields | null (CPU) |

GRPO (`posttrain.grpo.train_grpo`, 4 steps, 2 prompts/step, group size 2, 24 new tokens, KL 0.01):

| metric | value |
|---|---|
| reward calls / verified / rejected / passed | 16 / 16 / 0 / 1 |
| unparseable completions | 15 of 16 |
| reward mean per step | 0.0, 0.0, 0.25, 0.0 |
| steps with a gradient update | 1 of 4 (others had no group with reward variance) |
| mean step time (steps 1 to 3) | 0.665 s |
| breakdown: generation and old log-probs (no grad) / reward replay and verify / policy forward with grad / other | 0.195 / 0.206 / 0.034 / 0.231 s |
| peak CPU RSS | 1308.9 MB |
| reference model unchanged | true |

With 4 SFT steps instead of 300 (an earlier run), the model never produced valid JSON and all
4 GRPO steps were skipped for zero reward variance; the longer SFT warm-up is why the defaults use 300 steps.

## Independent replay seal (`posttrain/replay_seal.py`)

Separately from LabDojo, this repo has its own small utility, written for this repo:

- `seal_record(inputs, actions, observations, outcome)` stores canonical JSON (sorted keys,
  no whitespace, ASCII, NaN rejected) and a SHA-256 over all four fields plus a format tag.
- `verify_record(record, checker, expected_inputs=...)` recomputes the digest, binds the
  record to the host's inputs, replays `actions` through a deterministic
  `checker(inputs, actions) -> (observations, outcome)`, and raises `ReplayMismatch`
  (`digest`, `inputs`, `observations`, `outcome`, `replay_error`, ...) on any difference.
- `ReplayVerifier.reward(record)` returns 0 for a rejected record and counts the reason.

Applied to the protocol trajectory RLVR reward (`posttrain/trajectory_rlvr.py`):
`seal_trajectory_rollout` seals a scored rollout (for example on a rollout worker) and
`make_replay_verified_trajectory_reward_fn` verifies `meta["sealed_record"]` before using
its reward. Protocol graphs always come from the host registry, never from the record.
Tests show that an inflated reward, a swapped completion, an edited action with a
recomputed digest, and edited inputs all score 0 and are counted.

## GPU training entry point: SFT then multi-turn GRPO

`scripts/train_labdojo_gpu.py` (logic in `posttrain/labdojo_train.py`) trains a Hugging Face
chat model, for example `Qwen/Qwen3-1.7B` or `Qwen/Qwen3-8B` with LoRA, on LabDojo:

1. **Demonstrations.** Verified reference episodes on dev-split seeds become SFT rows
   (`generate_demonstrations`, re-checked by `verify_demonstrations`).
2. **SFT.** Completion-only cross-entropy on those rows, rendered with the tokenizer's chat
   template (thinking disabled when the template supports `enable_thinking`).
3. **GRPO with multi-turn on-policy rollouts.** Each step samples (task, dev seed) pairs. For
   each pair the current policy plays `group_size` full episodes from the first turn, sampling
   one JSON decision per turn until the episode ends or `max_turns` is reached. Each episode is
   sealed and scored only by LabDojo `verify_reward` after replay; a record that fails replay
   gets reward 0 and is counted as rejected. Advantages are group-normalized. The loss is the
   policy-gradient term over generated tokens of every turn plus a k3 KL penalty to the policy
   after SFT (`--kl-beta`).
4. **Held-out evaluation.** Greedy multi-turn rollouts on public-split seeds (default 2000 and
   2001), which are disjoint from the dev seeds. The script refuses dev seeds for evaluation and
   non-dev seeds for training. Evaluation runs before SFT, after SFT and after GRPO, and reports
   strict pass, parse failures, rejected records, and a tamper check that edits each sealed
   evaluation record twice and counts replay rejections.

`--seeds` runs the whole pipeline once per training seed. Each seed writes `seed<seed>/summary.json`,
the saved model, and `seed<seed>/profile/` with per-step `steps.jsonl` (step time, throughput,
phase breakdown), `summary.json`, a torch profiler `trace.json` with `top_ops.txt`, and
`nvidia_smi.jsonl` (utilization and memory sampled once per second when `nvidia-smi` exists).
Peak allocated and reserved GPU memory are recorded on CUDA.

```bash
# GPU
LABDOJO_ROOT=/path/to/LabDojo python scripts/train_labdojo_gpu.py \
    --model Qwen/Qwen3-1.7B --lora --seeds 0 1 2 --out outputs/labdojo/qwen3_1.7b

# CPU smoke of the same entry point on the tiny random GPT-2 with LoRA
LABDOJO_ROOT=/path/to/LabDojo python scripts/train_labdojo_gpu.py --tiny --lora --device cpu --seeds 0 \
    --sft-steps 20 --grpo-steps 2 --group-size 2 --max-new-tokens 32 \
    --out outputs/labdojo/train_cpu_smoke --summary results/labdojo/train_cpu_smoke_summary.json
```

### Measured CPU smoke of the training entry point

Tiny random GPT-2 with LoRA (r=16, alpha=32; 2,048 trainable of 285,248 parameters), all five
shipped tasks, training episode seeds 0-3 (dev), held-out episode seeds 2000-2001 (public),
20 SFT steps, 2 GRPO steps, group size 2, 2 pairs per step, at most 32 new tokens per turn,
16 turns per episode. Wall time 155.2 s on CPU. This is a code check, not a model result: the
random tiny model never produced a parseable decision.

| | Value |
| :--- | ---: |
| Demonstration episodes / verified / passed / SFT rows | 20 / 20 / 20 / 65 |
| SFT loss, step 0 to step 19 | 5.5778 to 5.5649 |
| SFT mean step time | 0.0402 s |
| GRPO rollouts / verified / rejected / strict pass | 8 / 8 / 0 / 0 |
| GRPO turns / parse failures | 128 / 128 |
| GRPO groups with zero reward variance | 4 of 4 |
| GRPO mean step time (rollout generate / log-prob forward+backward / replay verify) | 5.445 s (3.399 s / 1.854 s / 0.016 s) |
| Held-out episodes per evaluation | 10 |
| Held-out strict pass, before SFT / after SFT / after GRPO | 0 / 0 / 0 |
| Held-out parse failures per evaluation (160 turns) | 160 |
| Held-out rejected records per evaluation | 0 |
| Tamper check per evaluation: edited records / rejected | 20 / 20 |

The torch profiler traces were written for both stages. `nvidia-smi` is not installed on this
machine, so the utilization summary is null and `nvidia_smi.jsonl` is empty.

## Not done

- No GPU runs, no runs with a real model, and no evaluation results on LabDojo.
- TRL `GRPOTrainer` with `trl_reward_func()` and `scripts/train_sft.py` on LabDojo rows were not run.
- `lang="zh"` episodes are not used.

## Root-Cause Findings & Pipeline Fixes (`#104`, `#105`, pending A6000 rerun)

Diagnosis of the first 3-seed RTX A6000 run (`results/labdojo/a3_labdojo_a6000_summary.json`, Qwen3-1.7B LoRA, seeds `0-2`, `demo_seeds = train_episode_seeds = [0, 1, 2, 3]`):

1. **Zero-variance GRPO groups (`#104`, 245/300 groups, 98/150 steps with `policy_gradient_term == 0`)**:
   - SFT trained for 200 steps over 65 rows (`[0, 1, 2, 3]`, driving loss to `0.0000`), and GRPO then sampled the **same** seeds `[0, 1, 2, 3]` where the SFT policy already passed `85.3%` (`1023/1200`) of rollouts.
   - **Fixes**: `scripts/train_labdojo_gpu.py` now defaults to strictly disjoint SFT demonstration seeds (`--demo-seeds 0..7`) vs GRPO training seeds (`--train-episode-seeds 100..111`, enforced by `split_seeds`), adds `--reward-mode graded` (using LabDojo's replay-verified `grade["score"]` in `[0, 1]`, e.g. `0.75` partial credit on `queue`), adds DAPO-style dynamic resampling (`--dynamic-sampling-max-rounds`), optional `--skip-zero-variance-steps`, per-group `(task, seed, rewards, scores, strict_passes)` logging in `history`, and persists per-stage transcripts and sealed records under `eval/<stage>/{episodes,records}.jsonl`.
2. **`queue` and `colorimeter` 0/6 held-out strict passes (`#105`)**:
   - **Spurious 2x2 correlation in `queue` seeds `0-3`**: Every `calibrated_s2=True` training episode (`seed 0`) had `order=["C2","C1"]` and every `calibrated_s2=False` training episode (`seeds 1-3`) had `order=["C1","C2"]` (2/4 quadrants covered). Both held-out `public` seeds (`2000`: `cal=False, ["C2","C1"]`; `2001`: `cal=True, ["C1","C2"]`) fall in the **two unseen quadrants**. Expanding to `seeds 0..7` covers all 4/4 quadrants.
   - **Concentration gap & disabled scratchpad on `colorimeter`**: All 4 training seeds `0-3` lie at the extremes (`0.038, 0.047, 0.106, 0.116` mM; `0` in `[0.055, 0.095]` mM where both held-out seeds `2000` at `0.067` mM and `2001` at `0.081` mM sit), and `enable_thinking=False` was hardcoded, preventing scratchpad arithmetic before JSON submission.
   - **Fixes**: Added per-task demo seed overrides (`--task-demo-seeds colorimeter=0:16 queue=0:16`), `inspect_task_seed_coverage`, `--eval-train-seeds` (to separate memorization from task difficulty), `classify_episode_failure` + saved per-stage transcripts/grader details, and opt-in `--enable-thinking`.

Recommended A6000 rerun command (`#104` + `#105`, pending GPU):

```bash
LABDOJO_ROOT=/path/to/LabDojo python scripts/train_labdojo_gpu.py \
    --model Qwen/Qwen3-1.7B --lora --seeds 0 1 2 \
    --demo-seeds 0 1 2 3 4 5 6 7 \
    --task-demo-seeds colorimeter=0:16 queue=0:16 \
    --train-episode-seeds 100 101 102 103 104 105 106 107 108 109 110 111 \
    --eval-episode-seeds 2000 2001 2002 2003 \
    --reward-mode graded --dynamic-sampling-max-rounds 2 --skip-zero-variance-steps \
    --eval-train-seeds --out outputs/labdojo/qwen3_1.7b_v2 \
    --summary results/labdojo/a3_labdojo_a6000_v2_summary.json
```
