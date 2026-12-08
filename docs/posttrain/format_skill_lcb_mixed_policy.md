# Format-free eval, CALiSol LCB oracle, mixed-policy groups (#81, #80, #79)

Three first versions of open ideas. Each one runs on CPU with unit tests. GPU
runs that are still needed are listed at the end of each section. Every number
below comes from a command that was run on CPU in this repo.

## #81 Format-free option-likelihood eval (`labeval/likelihood.py`)

Ranks multiple-choice options by log-likelihood under the policy. There is no
generation and no answer tag. Covers LAB-Bench ProtocolQA + CloningScenarios
(141 items, same seeded option order as the generative eval) and BioProBench
PQA test.

| mode | what it scores |
|---|---|
| `sum` | sum of option-token log-probs given the question |
| `mean` | the sum divided by option length in tokens (headline) |
| `calibrated` | `log p(option \| question) - log p(option \| "Answer:")` (domain-conditional PMI) |
| `choices_only_mean` | `mean` with the question hidden and only the options shown (per-model shortcut control) |
| `constrained_letter` | generative LAB-Bench prompt with `[ANSWER]` already opened, next token restricted to valid letters (constrained-decoding control) |

Refuse option: excluded from the likelihood modes, because a short generic
refusal string has a likelihood that says little about knowledge. The rate at
which it would have won is logged as `refuse_win_rate`. The constrained-letter
control keeps the refusal letter, as the generative eval does.

Reporting: pooled accuracy and per-family accuracy with 95% percentile
bootstrap CIs (`posttrain.eval_suite.bootstrap_ci`), the family macro to match
the committed generative macros (base 0.0046, SFT 0.3302, MPO 0.2712, GDPO
0.3455), the generative-minus-likelihood gap, per-item paired bootstrap and
exact McNemar between two arms (`compare`), and the issue's kill rule
(`check_kill_criterion`).

```bash
python -m labeval.likelihood --model tiny --benchmarks labbench --limit-per-subset 3   # CPU smoke
python -m labeval.likelihood --model Qwen/Qwen3-8B --name base_qwen3_8b --arm base --dtype bf16
python -m labeval.likelihood --model Qwen/Qwen3-8B --adapter <sft_adapter_dir> --name sft_qwen3_8b --arm sft
python -m labeval.likelihood compare results/protocol_reasoning/likelihood/likelihood_sft_qwen3_8b.json \
    results/protocol_reasoning/likelihood/likelihood_base_qwen3_8b.json
```

Still to run on a GPU node: base Qwen3-8B and Qwen3-1.7B, and regenerated SFT
and GDPO adapters (the adapters are not committed). The README transfer claim
is not updated until those numbers exist.

## #80 Ensemble LCB surrogate and held-out oracle for CALiSol (`bioenvs/calisol_surrogate.py`)

- VTF-style features: `1000/(T - T0)` for `T0` in {120, 160} K, `1000/T`, `c`,
  `log c`, `c^2`, `c * VTF`, salt one-hot, solvent fractions, unit/basis flags.
  The target is `log k`.
- `GBMRegressor`: a numpy histogram gradient-boosted tree regressor (no new
  dependency).
- `fit_ensemble`: 5 members on DOI-level bootstrap resamples of *train*
  records. `lcb(k) = mean - k * std` in log space.
- `fit_oracle`: one GBM on *val* DOIs only. Both functions refuse records from
  the wrong split.
- `TrainAtlasIndex`: vectorized `formulation_distance` to the nearest train
  record (tested equal to the scalar function) and atlas membership by
  composition key.
- `CALiSolDesignLCB`: `calisol_design` plus a `reward/lcb` GDPO channel. With
  `keep_support=False` it drops the support channel. It is not registered in
  `bioenvs.REGISTRY`.

Steps 1 and 2 (no policy; candidates are perturbed train records):

```bash
python scripts/posttrain/calisol_lcb_oracle.py   # ~30 s on CPU
```

Output: [`results/posttrain/calisol_lcb_oracle/summary.md`](../../results/posttrain/calisol_lcb_oracle/summary.md).
On this run the val-DOI oracle keeps a test-DOI Spearman of 0.7065 on records far from
train (distance >= 0.4, n=1148), above the 0.5 success bar and the 0.3 kill
bar. But no LCB arm with k >= 1 beats `nearest_train_record` on oracle
conductivity: 7.4777 mS/cm for the lookup, against 6.2660 (top 100, k=1) and
6.7468 (top-1 per task, k=2). So the step-2 success criterion is not met with
perturbation candidates. The 3-seed GDPO-with-LCB run is gated on step 2, so
it was not started.

## #79 Mixed-policy GRPO groups (`posttrain/mixed_policy.py`)

A standalone trainer. `posttrain/grpo.py` is unchanged. For each prompt it
samples `group_size - 1` on-policy completions and adds one verified
off-policy trace, then standardizes advantages over the mixed group. Trace
tokens use LUFFY's policy shaping `f(p) = p / (p + 0.1)` with the behaviour
probability set to 1 and no clipping. On-policy tokens use the usual clipped
ratio. The frozen-reference k3 KL (0.01) stays on every token.

Trace sources, both checker-filtered on BioProBench *train* rows only:
`gold_traces` (train answers rendered in the answer-tag format; on the train
split every PQA, ORD and ERR row scores 1.0) and `load_teacher_traces`
(a JSONL of teacher completions, for example Qwen3-8B SFT outputs). A
non-train env is rejected.

The trainer logs the per-step zero-variance group fraction for the on-policy
members and for the mixed group.

Kill pre-check from the committed exp18 logs:

```bash
python scripts/posttrain/summarize_zero_variance.py
```

[`results/posttrain/exp18_zero_variance_summary.json`](../../results/posttrain/exp18_zero_variance_summary.json):
the `gspo_true` arm has a mean zero-variance group fraction of 0.7056 (per seed
0.6778 / 0.75 / 0.6889). That is far above the 0.20 kill threshold, so the idea
is not killed by this rule.

Still to run on a GPU node: 3 seeds of Qwen3-1.7B on the exp18 protocol
(30 steps, 6 prompts, group 6, PQA+ORD+ERR v3 train, k3 KL 0.01) for the
mixed arm, plus a TROPD arm (`posttrain/distill_opd.py`) with the same teacher
and step budget:

```bash
python -m posttrain.mixed_policy --model Qwen/Qwen3-1.7B --lora --source gold --seed 0 --eval \
    --output outputs/mixed_policy/gold_seed0.json
python -m posttrain.mixed_policy --model Qwen/Qwen3-1.7B --lora --source teacher \
    --teacher-traces <teacher.jsonl> --seed 0 --eval --output outputs/mixed_policy/teacher_seed0.json
```
