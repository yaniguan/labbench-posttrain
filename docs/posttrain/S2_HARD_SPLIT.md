# S2-hard: a harder held-out typed-IR split for S2

S2 (NL protocol to typed action IR) is saturated by SFT: exact step rate 0.971
(docs/posttrain/reward_ablation.md). Its held-out items are mostly templated robot
instructions. S2-hard uses real biology protocol text and the S2H-IR v1 label format
defined in `posttrain/s2_hard_ir.py`.

## Data

Builder: `scripts/posttrain/build_s2_hard.py`. Source rows are the `real_benchmark`
biology protocols in the protocol collection (domains molecular_biology, cell_culture,
biochemistry_assay, other). Gold IR comes only from the deterministic rule builder
`build_ir` (annotator `rule:s2h-v1`); no model labels.

Held out by protocol family:

| split | families | items |
|---|---|---:|
| train | other (854), molecular_biology (387) | 1241 |
| val | other, molecular_biology | 133 |
| test | biochemistry_assay (272), cell_culture (336) | 608 |

From 2969 candidate rows: 19 duplicate sources, 943 with fewer than 2 gold steps and
4 with schema-invalid gold were dropped. 21 test items sharing a 13-gram with the
S2-hard training prompts were dropped; 0 remaining test items share a 13-gram with the
S2 SFT training prompts.

The test split has 608 items, below the roughly 1000 target, because the family hold-out
leaves only two families for test and the builder finds no action in many short steps.

Test strata (an item can be in several): repeated_steps 489, implicit_target 290,
shorthand 274, tacit 257, branch_timing 252, unit_variety 116, distractor_numbers 70,
long (>24 gold steps) 40, plain 37. Mean gold steps 10.1, max 78. 397 test items have a
counterfactual pair that changes one quantity in the source and rebuilds the gold.

## CPU baselines (exact step rate)

`scripts/posttrain/s2_hard_baselines.py`, results in `results/posttrain/s2_hard/baselines.json`.

| baseline | S2-hard test (608) | old S2 test (400) |
|---|---:|---:|
| rule parser `parse_procedure` | 0.0408 | 0.0000 |
| format copy (most frequent train answer) | 0.0258 | 0.7388 |

On S2-hard the rule parser reaches field F1 0.135 and action F1 0.399, and passes the
closed-schema gate on 0.291 of items. Copying the unchanged gold of a counterfactual's
original text scores exact step rate 0.860 and field F1 0.787 on the 397 pairs, so a
model that ignores the changed quantity is penalized only partly by exact step rate.

Rule-parser exact step rate by stratum: plain 0.050, implicit_target 0.038,
repeated_steps 0.037, shorthand 0.034, tacit 0.030, unit_variety 0.025,
branch_timing 0.022, distractor_numbers 0.018, long 0.011.

The format-copy baseline scores 0.739 on the old S2 test split because one robot action
template is the most common answer there; on S2-hard it scores 0.026.

## Scenario and training

Scenario `s2_hard` in `posttrain/scenarios.py` uses the S2H reward
`gate * (0.4 action_f1 + 0.3 order + 0.3 field_f1)`; the format-only arm uses the S2H
closed-schema gate. Held-out metric: exact step rate. Sizes: 1241 SFT items, 300 SFT
steps, eval on all 608 test items, 40 GRPO steps.

`scripts/hoffman2/exp1_s2_hard.slurm` is a Slurm array of 10 tasks: indices 0-4 run the
core stage (SFT) for seeds 0-4, indices 5-9 wait for the matching SFT adapter and run
GRPO with the full reward and GRPO format-only. Profiling from the runner is written
under `profile/` (phase wall time, generation throughput, peak GPU memory, sampled GPU
utilization, torch profiler trace). `scripts/hoffman2/summarize_s2_hard.py` computes the
pass criteria: SFT exact step rate in [0.45, 0.65]; full minus format-only >= +0.05 with
2 sigma <= 0.04 over 5 seeds.

GPU results: pending.
