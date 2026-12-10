# Reward ablation across post-training methods

Status: **all 96 GPU runs finished.** The 8 PPO runs that ran out of memory were rerun on Dec 9
with the micro-batched PPO update and are included below. Every
number below is a real held-out measurement. Full tables (with training cost and per-job
profiling) are in `results/reward_ablation/summary.md`; per-run numbers and training curves are
in `results/reward_ablation/runs.json`. Both are regenerated with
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

RL budget: 40 steps (30 for S4), 8 prompts x 8 samples per GRPO-family step (8 x 4 for S4),
LoRA, lr 1e-5, KL 0.02. PPO uses 4 prompts x 2 samples per step (2 x 2 for S4) to bound memory,
so it sees fewer rollouts than GRPO. Preference methods: 150 steps, lr 2e-5.

Not run in this wave: a process reward model (PRM) and Try-Again style multi-turn retries.

Three seeds per arm. Go/no-go per reward: the true-reward GRPO arm must beat the format-only arm
on the held-out primary metric by more than `2 * sqrt(sd_true^2 + sd_format^2)`.

## Profiling

Every GPU stage records throughput (generated tokens/s), a step-time breakdown
(generate / reward / update), peak GPU memory, an `nvidia-smi` utilization trace, and one torch
profiler trace (`profile/<stage>/trace.json.gz`).

## Results

### Headline

* **No reward passes go/no-go.** In every scenario the true-reward RL arm is within 2 sigma of
  the format-only arm on the held-out primary metric (3 seeds).
* **S1 (protocol QA) is the only scenario with headroom**, and it shows a consistent but small
  true-reward edge: GRPO-true 0.517 accuracy vs 0.492 format-only and 0.485 random
  (delta 0.025, 2 sigma 0.045). More seeds or more RL steps are needed to resolve it.
* **S2 (typed IR) and S4 (device code) are saturated by SFT** (S2 exact step rate 0.971,
  S4 exact primitive sequence 1.000). Most RL arms leave the held-out scores exactly at the SFT
  values in every seed, consistent with most sampled groups having no reward variance, so the
  controls cannot be told apart from the true reward.
  These scenarios need harder held-out splits before they can test a reward.
* **S3 (scheduling)**: SFT already reaches 0.94 feasibility; GRPO-true and format-only tie on
  feasibility (0.956) and true reward (0.608 vs 0.602).
* **Offline preference methods are fragile on saturated tasks.** On-policy pairs from a strong
  SFT model are few and nearly tied (S4: 5 pairs in total), and DPO / IPO / SimPO collapse the
  output format (S4 exact sequence 0.04 / 0.00 / 0.00). ORPO and KTO, which keep an SFT-like
  term, stay close to SFT. Random-label DPO is not worse than DPO on S2-S4, another sign that
  the pairs carry little signal.
* **The learned reward model is weak and exploitable.** Held-out pairwise accuracy is 0.70 (S1),
  0.94 (S2, 9 pairs) and 0.68 (S3); Spearman vs the verifier is 0.11-0.37. On S3 seed 1, PPO on
  the RM learned to append a second fenced copy of its answer: the RM score kept rising while
  the verifier score fell from 0.53 to 0 by step 20 (held-out feasibility 0.0). The strict
  parser correctly rejects the duplicated output; this is reward hacking of the learned RM, not
  a harness bug.

### Held-out primary metric (mean ± sample std over seeds)

| Method | S1 accuracy | S2 exact step rate | S3 feasible | S4 exact primitive seq |
|---|---:|---:|---:|---:|
| base | 0.221 | 0.000 | 0.000 | 0.000 |
| SFT | 0.493 ± 0.026 | 0.971 ± 0.000 | 0.938 ± 0.027 | 1.000 ± 0.000 |
| DPO | 0.464 ± 0.048 | 0.559 ± 0.190 | 0.506 ± 0.109 | 0.039 ± 0.047 |
| IPO | 0.432 ± 0.033 | 0.063 ± 0.110 | 0.183 ± 0.307 | 0.000 ± 0.000 |
| SimPO | 0.445 ± 0.035 | 0.339 ± 0.152 | 0.448 ± 0.210 | 0.000 ± 0.000 |
| ORPO | 0.471 ± 0.015 | 0.866 ± 0.091 | 0.931 ± 0.029 | 0.975 ± 0.022 |
| KTO | 0.475 ± 0.036 | 0.865 ± 0.092 | 0.915 ± 0.028 | 0.981 ± 0.013 |
| DPO, random pairs | 0.458 ± 0.011 | 0.656 ± 0.153 | 0.783 ± 0.082 | 0.283 ± 0.491 |
| GRPO, true reward | **0.517 ± 0.015** | 0.935 ± 0.063 | 0.956 ± 0.019 | 1.000 ± 0.000 |
| GRPO, format-only | 0.492 ± 0.017 | 0.971 ± 0.000 | 0.956 ± 0.006 | 1.000 ± 0.000 |
| GRPO, random | 0.485 ± 0.029 | 0.971 ± 0.000 | 0.908 ± 0.013 | 0.997 ± 0.005 |
| GDPO, true (gated) | 0.507 ± 0.013 | 0.971 ± 0.000 | 0.946 ± 0.016 | 1.000 ± 0.000 |
| CISPO, true | 0.510 ± 0.017 | 0.971 ± 0.000 | 0.942 ± 0.010 | 1.000 ± 0.000 |
| PPO, true | 0.500 ± 0.022 | 0.925 ± 0.040 | 0.915 ± 0.025 | 0.992 ± 0.014 |
| PPO, learned RM | 0.490 ± 0.024 | 0.926 ± 0.044 | 0.627 ± 0.543 | 0.997 ± 0.005 |

### Held-out true reward and a second metric

| Method | S1 true reward | S2 exact match | S3 true reward | S3 beats LNS | S4 exact final volumes |
|---|---:|---:|---:|---:|---:|
| base | 0.234 | 0.000 | 0.000 | 0.000 | 0.000 |
| SFT | 0.395 ± 0.032 | 0.900 ± 0.000 | 0.590 ± 0.014 | 0.254 ± 0.024 | 1.000 ± 0.000 |
| GRPO, true reward | 0.425 ± 0.014 | 0.857 ± 0.075 | 0.608 ± 0.019 | 0.273 ± 0.014 | 1.000 ± 0.000 |
| GRPO, format-only | 0.399 ± 0.029 | 0.900 ± 0.000 | 0.602 ± 0.008 | 0.254 ± 0.030 | 1.000 ± 0.000 |
| GRPO, random | 0.389 ± 0.032 | 0.900 ± 0.000 | 0.571 ± 0.009 | 0.250 ± 0.017 | 1.000 ± 0.000 |
| GDPO, true (gated) | 0.414 ± 0.015 | 0.900 ± 0.000 | 0.600 ± 0.016 | 0.263 ± 0.017 | 1.000 ± 0.000 |
| CISPO, true | 0.414 ± 0.016 | 0.900 ± 0.000 | 0.601 ± 0.011 | 0.277 ± 0.028 | 1.000 ± 0.000 |

### Go/no-go per reward (GRPO true vs format-only, held-out primary metric)

| Reward | Delta vs format-only | 2 sigma | Delta vs random | Decision |
|---|---:|---:|---:|---|
| S1 protocol QA | +0.025 | 0.045 | +0.032 | NO-GO (consistent positive trend, underpowered) |
| S2 typed IR (v3) | -0.036 | 0.125 | -0.036 | NO-GO (saturated by SFT) |
| S3 scheduling | 0.000 | 0.040 | +0.048 | NO-GO (true and format-only tie; both beat random) |
| S4 device code | 0.000 | 0.000 | +0.003 | NO-GO (saturated by SFT) |

The same verdict holds for GDPO, CISPO, PPO-true and PPO-RM in every scenario, now with all
3 seeds for both PPO arms: no PPO arm beats format-only by more than 2 sigma (see
`results/reward_ablation/summary.md`). The best PPO delta is S1 PPO-true, +0.008 (2 sigma 0.055).
PPO-true and PPO-RM trail format-only on S2 (-0.046, 2 sigma 0.080 and -0.046, 2 sigma 0.088)
and PPO-true trails it on S3 (-0.042, 2 sigma 0.052); none of these gaps exceeds 2 sigma. S3
PPO-RM (0.627 ± 0.543) is dragged down by the seed 1 reward-hacking run (feasibility 0.0); the
other two seeds reach 0.925 and 0.956.

On the held-out true
reward, S1 GRPO-true leads format-only by 0.026 (2 sigma 0.065) and S3 by 0.006 (2 sigma 0.041).

### Profiling highlights

* Hardware: mostly RTX PRO 6000 Blackwell (96 GB), with some L40S, H100, H200 and A100 jobs.
* RL is generation-bound. Share of RL step time spent generating (GRPO-true, mean over seeds):
  S1 52%, S2 80%, S3 68%, S4 97%. Reward computation is negligible (at most 2.2 s per run, the
  S3 server-side decode included).
* GRPO step time: 10 s (S1), 27 s (S2), 22 s (S3), 91 s (S4, 640-token programs). Preference
  steps take 0.5-1.0 s and SFT steps 0.3-0.5 s.
* GPU utilization is 76-79% for S1 RL, 56-76% for S2, 52-65% for S3 and about 39% for S4, and
  34-59% for PPO, whose 8-rollout batches leave the GPU idle during decoding. Larger generation
  batches (or a dedicated inference engine) are the main speed lever.
* Peak memory: 69 GB for S1 SFT / RL on 96 GB GPUs; 18-31 GB for the other GRPO runs. The
  full-batch PPO update ran out of memory on long S1-S3 rollouts (8 of 96 jobs); it is now
  micro-batched (see below).

### PPO out-of-memory fix

`train_ppo` ran the old-policy, reference and update passes over the whole rollout batch at once,
so every row's full-vocabulary logits plus their float32 cross-entropy and entropy buffers were
alive together; long S1-S3 rollouts exceeded 44 GB (L40S) and, for S1, 95 GB. `train_ppo` now
takes `micro_batch_size`: the forward passes run in chunks and gradients are accumulated with
each chunk weighted by its share of completion tokens, so the token-level objective is unchanged
(`tests/test_ppo_micro_batch.py` checks the micro-batched update matches the full-batch one).
The logged entropy is computed without a graph when its coefficient is zero. The 8 failed PPO
runs were rerun with 2-row micro-batches on Dec 9 and all finished without running out of memory.
Their peak training memory was 16-31 GB, against 53-74 GB for the earlier PPO runs that completed
with the full-batch update.

### What this means for the rewards

The patched verifiers are not shown to carry signal beyond format compliance at this scale.
The reason differs by scenario: S2 and S4 are solved by SFT, so no reward can be tested on these
splits; S3 rewards feasibility, which format-only training already gets; S1 shows the expected
ordering (true > format > random) but needs more seeds or steps. Next steps: harder held-out
splits for S2/S4 (longer protocols, unseen verbs and labware), more seeds for S1, and an RM
trained on more and harder pairs before using it as a PPO reward.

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
