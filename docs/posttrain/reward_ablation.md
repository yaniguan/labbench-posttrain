# Reward ablation across post-training methods

Status: **harness landed, GPU runs pending.** Every number in the results section is either a
real measurement or marked `pending`. The tables are regenerated from the run outputs with
`scripts/posttrain/summarize_reward_ablation.py`.

## Question

Do the patched rewards (see `reward_design_v3.md`) carry real signal, or does a policy improve
just as much when it is trained on format-only or random rewards? And how do supervised,
preference and RL post-training methods compare when they all see the same verifier?

## Scenarios

| ID | Task | Gate | Primary channel | Shaping | Held-out metrics (not rewards) |
|---|---|---|---|---|---|
| S1 | Protocol QA (BioProBench PQA / ORD / ERR) | answer parsed | task score (PQA fair abstain) | - | accuracy, parsed |
| S2 | NL protocol -> typed action IR (protocol2actions) | v3 closed schema | v3 ordered-action score | F1, param score | exact match, exact step rate, empty-param excess, v1/v2/v3 totals |
| S3 | Job-shop scheduling as a priority list, decoded server-side | feasible schedule | makespan improvement over a base dispatch rule | tardiness | feasible rate, gap to lower bound, beats-LNS rate |
| S4 | Liquid-handling protocol code, mock simulated | runs, has commands, declared liquids == spec | primitive-sequence LCS-F1 | final volumes | sim ok, exact primitive sequence, exact final volumes |

S1 uses BioProBench (CC-BY-NC, research only). LAB-Bench is evaluation-only. The OCSR frozen
test split is not used; the OCSR fix is covered by unit tests only (no image pipeline here).

## Methods

All runs start from Qwen3-1.7B with a LoRA (r=16) SFT warm start on the same scenario data.

| Family | Method | Reward / data |
|---|---|---|
| Supervised | SFT | reference completions |
| Preference (offline) | DPO, IPO, SimPO, ORPO, KTO | on-policy SFT samples (k=4) ranked by the patched verifier, margin >= 0.1 |
| Preference control | DPO-random | the same pairs with chosen/rejected flipped at random |
| Reward model | Bradley-Terry RM (value head on the LoRA LM) | the same pairs; scored by held-out pairwise accuracy and Spearman vs the verifier |
| RL (critic-free) | GRPO / RLVR | patched verifier |
| RL controls | GRPO-format, GRPO-random | format gate only / seeded coin flip |
| RL variants | GDPO (gated, std floor 0.05), CISPO | patched verifier |
| RL (critic) | PPO with value head | patched verifier |
| RL (learned reward) | PPO-RM | the BT reward model; gold metric is still the verifier |

Not run in this wave: a process reward model (PRM) and Try-Again style multi-turn retries.

Three seeds per arm. Go/no-go per reward: the true-reward GRPO arm must beat the format-only arm
on the held-out primary metric by more than `2 * sqrt(sd_true^2 + sd_format^2)`.

## Profiling

Every GPU stage records throughput (generated tokens/s), a step-time breakdown
(generate / reward / update), peak GPU memory, an `nvidia-smi` utilization trace, and one torch
profiler trace (`profile/<stage>/trace.json.gz`).

## Results

### Pipeline check

The full core stage (base eval, SFT, pair building, reference log-probs, DPO, IPO, SimPO, ORPO,
KTO, DPO-random, BT reward model) and the RL stage were run end to end with a small model and tiny
sizes (`--smoke`) to validate the harness. These runs only check that the pipeline works and are
not reported as results.

### Scenario tables

pending: GPU jobs are queued. Each scenario gets a table of held-out primary and secondary
metrics (mean ± sd over 3 seeds) for every method above, plus the base model.

### Go/no-go per reward

| Reward | true vs format-only (primary metric) | Decision |
|---|---|---|
| S1 protocol QA | pending | pending |
| S2 typed IR (v3) | pending | pending |
| S3 scheduling | pending | pending |
| S4 device code | pending | pending |

### Reward model quality

| Scenario | Held-out pairwise accuracy | Spearman vs verifier |
|---|---|---|
| S1-S4 | pending | pending |

### Rescoring earlier protocol2actions checkpoints

The earlier Qwen2.5-7B-Instruct checkpoints (LoRA adapters for SFT, DPO and GRPO) were rescored
with `scripts/posttrain/rescore_protocol2actions.py`: first n test items, chat template, greedy
decoding, one H200, 16 minutes in total. `v2`/`v3` totals are on a 0-2 scale (`_x2`).

| Checkpoint | v1 total (n=60, 192 tok) | v1 total (n=400, 512 tok) | v2 total (n=400) | v3 total (n=400) | v3 gate pass | exact step rate | old schema valid (n=400) |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 0.5259 | 0.4024 | 0.0944 | 0.0 | 0.0 | 0.0 | 0.285 |
| SFT | 0.3285 | 0.3507 | 0.0594 | 0.0 | 0.0 | 0.0 | 0.260 |
| DPO | 0.4261 | 0.3031 | 0.1995 | 0.0 | 0.0 | 0.0 | 0.1425 |
| GRPO | 0.3261 | 0.3525 | 0.0594 | 0.0 | 0.0 | 0.0 | 0.260 |

None of the four checkpoints produces a single output that passes the v3 schema gate, and none
gets a single step exactly right. Their outputs use free-form verbs and keys (for example
`pick_up` with `color`/`object`, or `temperature: "500.0 C"` as a string), which v1 still
partly rewarded. The earlier 0.4926 v1 figure for GRPO was measured in an earlier evaluation run and is not reproduced here; under
this protocol no post-trained checkpoint beats the base model on v1 at n=400 either.

## Reproduce

```bash
python scripts/posttrain/run_reward_ablation_gpu.py --scenario s2 --seed 0 --stage data  --out-root RES --ckpt-root CK
python scripts/posttrain/run_reward_ablation_gpu.py --scenario s2 --seed 0 --stage core  --out-root RES --ckpt-root CK
python scripts/posttrain/run_reward_ablation_gpu.py --scenario s2 --seed 0 --stage rl --methods grpo_true,grpo_format --out-root RES --ckpt-root CK
python scripts/posttrain/summarize_reward_ablation.py --root RES --out results/reward_ablation
```

The core stage and each RL method are resumable; finished parts are skipped on restart.
