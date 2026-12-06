# Biological protocol reasoning: LAB-Bench eval and BioProBench RL environments

## 1. Eval design

- Data: public LAB-Bench. The protocol subset is 741 questions in three families.
  - ProtocolQA (108): a written protocol plus a bad result, pick the fix. Only 24 distinct protocols, so the real sample size is closer to 24.
  - CloningScenarios (33): multi-step cloning design.
  - SeqQA (600): PCR, digest and ORF calculations.
- I also ran the other five families (1,226 questions) closed-book: LitQA2, DbQA, SuppQA, FigQA, TableQA.
- Setup: LAB-Bench zero-shot CoT prompt, temperature 0, with its "Insufficient information" option. Two answer orders. Output cap 12k tokens. GLM questions that hit the cap were re-run at 32k (ProtocolQA and Cloning only).
- Metrics: accuracy = correct / all. Coverage = answered / all (cut-off outputs count as unanswered). Precision = correct / answered. F1 = harmonic mean of precision and coverage. Macro = average over families. Chance is about 0.19.
- Limit: ProtocolQA is troubleshooting only. It has no planning items and about 2 counterfactual items.

## 2. Eval results

Trunc = share of outputs that hit the max_tokens cap.

| view | model | accuracy | coverage | precision | F1 | trunc |
|---|---|---|---|---|---|---|
| ProtocolQA (108) | Haiku 5.5 | 0.64 | 0.82 | 0.78 | 0.80 | 0.00 |
| | GPT 6 Luna | 0.65 | 0.84 | 0.78 | 0.81 | 0.00 |
| | GLM 5.3 flash | 0.66 | 0.91 | 0.73 | 0.81 | 0.08 |
| macro, 3 core families | Haiku 5.5 | 0.70 | 0.89 | 0.78 | 0.83 | 0.02 |
| | GPT 6 Luna | 0.65 | 0.84 | 0.77 | 0.81 | 0.00 |
| | GLM 5.3 flash | 0.38 | 0.54 | 0.70 | 0.58 | 0.54 |
| macro, no SeqQA | Haiku 5.5 | 0.63 | 0.87 | 0.73 | 0.79 | 0.01 |
| | GPT 6 Luna | 0.61 | 0.82 | 0.75 | 0.78 | 0.00 |
| | GLM 5.3 flash | 0.41 | 0.63 | 0.60 | 0.61 | 0.20 |
| macro, all 8 (one order) | Haiku 5.5 | 0.595 | 0.85 | 0.69 | 0.74 | 0.01 |
| | GPT 6 Luna | 0.596 | 0.86 | 0.69 | 0.75 | 0.00 |
| | GLM 5.3 flash | 0.42 | 0.59 | 0.66 | 0.61 | 0.44 |

- Haiku and GPT are not significantly different in any view. The gap is -4.5 points on the core subset, -1.6 without SeqQA, 0.0 over all 8. Haiku's core lead comes from SeqQA and from answering more questions, not from higher precision.
- On ProtocolQA all three tie at 0.64 to 0.66. The interval is about 7 to 10 points either side. When they answer, they are still wrong 22 to 27% of the time.
- GLM's low score is mostly truncation. 45 to 61% of its outputs were cut off at 12k on the text-heavy families. It also uses about 7k tokens per question, against 1.1k to 1.4k for the others.
- Haiku returned an empty content-filter response on 24 of 1,967 questions. Counted as wrong.
- LAB-Bench alone is a weak basis for picking a base model.

### Token budget

ProtocolQA and Cloning only (141 questions, one answer order). Three budgets: 4k and 12k fixed, and as needed (64k cap, applied to questions cut off at 12k). The 4k row is simulated from the 12k run: an output over 4,096 tokens would have been cut. Four GLM requests were still running when I stopped, so they count as cut off. GLM's as-needed row is a lower bound.

| model | budget | ProtocolQA acc | Cloning acc | macro acc | coverage | precision | F1 | trunc (PQA / Cloning) | tokens per question |
|---|---|---|---|---|---|---|---|---|---|
| Haiku 5.5 | 4k | 0.67 | 0.45 | 0.56 | 0.79 | 0.70 | 0.74 | 0.00 / 0.24 | 1,879 |
| | 12k | 0.67 | 0.58 | 0.62 | 0.88 | 0.71 | 0.78 | 0.00 / 0.03 | 2,096 |
| | as needed | 0.67 | 0.61 | 0.64 | 0.90 | 0.71 | 0.79 | 0.00 / 0.00 | 2,256 |
| GPT 6 Luna | 4k | 0.66 | 0.42 | 0.54 | 0.69 | 0.78 | 0.73 | 0.00 / 0.24 | 1,442 |
| | 12k | 0.66 | 0.58 | 0.62 | 0.82 | 0.76 | 0.78 | 0.00 / 0.00 | 1,603 |
| | as needed | 0.66 | 0.58 | 0.62 | 0.82 | 0.76 | 0.78 | 0.00 / 0.00 | 1,603 |
| GLM 5.3 flash | 4k | 0.51 | 0.06 | 0.28 | 0.35 | 0.89 | 0.41 | 0.34 / 0.94 | 3,003 |
| | 12k | 0.60 | 0.12 | 0.36 | 0.46 | 0.80 | 0.52 | 0.23 / 0.79 | 7,590 |
| | as needed | 0.70 | 0.33 | 0.52 | 0.74 | 0.68 | 0.71 | 0.06 / 0.36 | 18,952 |

- Haiku and GPT barely change above 4k. They only lose at 4k on Cloning.
- GLM gets better at every step. ProtocolQA goes 0.51, 0.60, 0.70. Cloning goes 0.06, 0.12, 0.33, and 36% of outputs still hit 64k.
- Median tokens are close (GLM 1,988, Haiku 783, GPT 298). But a tenth of GLM's questions use the full 64k, so its mean cost is 9 to 14 times higher.
- With budget as needed: Haiku 0.64, GPT 0.62, GLM 0.52 (macro accuracy). Haiku and GPT are within noise. ProtocolQA is a tie. GLM is far behind on Cloning.

## 3. RL environments

- I built one environment per BioProBench task: PQA, ORD, ERR, GEN.
- I skipped REA. Its train file is empty and it needs an LLM judge.
- Every reward is plain code, in [0, 1], and logs its parts. That is RLVR, no reward model and no judge.
- Some parts are exact checks (PQA correct, ORD exact order, ERR detect). Others compare to one reference by similarity (ORD tau, ERR repair, GEN). A valid answer can differ from the reference.
- The weights are my choice. I did not tune them.

| task (train size) | data | what it tests | reward and why |
|---|---|---|---|
| PQA (47k) | One step with a blank: parameter, reagent or operation, 5 choices | Quantities, reagents, operations | 0.8 x correct + 0.2 x calibration. The model gives a 0-100 confidence, scored with Brier. Confident misses lose most. |
| ORD (28k) | Shuffled steps or section titles (I keep 2 to 12) | Order and dependencies | 0.5 x exact + 0.5 x max(0, Kendall tau). Partial orders get credit. Random orders get about 0.2. |
| ERR (93k) | A step plus context. Corrupted steps have one injected error | Find the error, fix it, don't flag good steps | Default `v3` balances the corpus to a 1:3 clean-to-corrupted step ratio (retaining 100% of corrupted steps and a deterministic 1-in-3 clean control subset) and scores `1.0` for `"True"` on clean steps and `0.25 x detect + 0.75 x repair` on corrupted steps so constant policies stay below `0.30` (`always True`: `0.275`, `always False`: `0.181`). Legacy `v2` (`0.4 x detect + 0.6 x repair` on unsubsampled rows) is preserved via `reward_version="v2"` for historical comparison. Copying the bad step earns 0 repair. |
| GEN (107k) | A title and a reference step list (I keep 3 to 25 steps) | Write a full, ordered protocol with numbers | 0.6 x step F1 + 0.2 x order + 0.2 x numbers and units. Output over 3x the reference length is clipped. `reward_version="v4"` (opt-in; defaults and configs stay on `v3`) canonicalises quantities before matching: unit synonyms, SI scaling, thousands separators and case-sensitive molarity. |

> **Reward version change (GEN `v4`).** `v4` changes how the GEN numbers-and-units term is scored, so GEN scores computed with `reward_version="v4"` are **not comparable** with earlier GEN scores from `v1`–`v3` runs, including every result reported in this document. Compare runs only within the same reward version. ERR scoring is identical in `v3` and `v4`.

### CALiSol-23 design & prediction environments (`bioenvs/calisol.py`)

- `calisol_design` scores candidate Li-ion electrolyte formulations `(salt, molarity, solvent fractions)` against a conservative Gaussian kernel over measured `CALiSol-23` records in a 5 K temperature band, capped at `k_max`. **Scope and non-leakage rule:** this reward measures recall/interpolation toward the best measured experimental record (`oracle_formulation`), not open-ended de novo discovery beyond the measured atlas; `atlas_records` and `oracle_formulation` must never appear in prompts, tool outputs, or training text (enforced by `tests/test_calisol_rlvr_suite.py`).
- Nearby 5 K bands that share the same `oracle_formulation` are merged into a single representative task (`deduplicate_oracles=True`):
  - `train`: `85` raw bands -> `24` merged tasks (`24` distinct oracles, `0.042` share per oracle).
  - `val`: `22` raw bands -> `13` merged tasks (`13` distinct oracles, `0.077` share per oracle).
  - `test`: `22` raw bands -> `8` merged tasks (`8` distinct oracles, `0.125` share per oracle).
- `python -m bioenvs.audit` reports `calisol_design` (`val` and `test`) next to memorization/lookup baselines: `oracle` (`val 0.993`, `test 0.990`), `best constant train answer` (`val 0.015`, `test 0.070`), `random valid answer` (`val 0.009`, `test 0.017`), and `nearest train record` (`val 0.367`, `test 0.086`).
- `calisol_predict` scores forward `(k_hat, sigma_hat)` conductivity predictions on zero-DOI-overlap splits with strictly proper Gaussian log-score uncertainty calibration (`oracle = 1.000`, `constant k=5.0, sigma=2.0 = 0.391`, `random valid k, inflated sigma=30 = 0.306` on `test`).

Baseline mean reward on 100 test prompts, greedy:

| env | Haiku 5.5 | GPT 6 Luna | GLM 5.3 flash |
|---|---|---|---|
| PQA | 0.67 | 0.73 | 0.64 |
| ORD | 0.66 | 0.70 | 0.60 |
| ERR | 0.60 | 0.55 | 0.44 |
| GEN | 0.22 | 0.19 | 0.22 |

- At 4 samples per prompt, 84 to 90% of PQA and GEN prompts have reward variance. Only 8 to 34% of ORD and ERR prompts do. Those two need bigger groups or filtering.
- Spurious rewards (Shao et al., 2026): random rewards raised MATH-500 by 21.4 points on Qwen2.5-Math-7B, against 29.1 for ground truth. They did not help Llama or OLMo. So a gain from training needs a control to compare with.
- Each env has `reward_mode`: true, random, format, incorrect (a plausible wrong label). Controlled 3-seed `Qwen/Qwen3-1.7B` runs across `true`, `random`, and `format` modes were executed on UCLA Hoffman2 (`#18`; see Section 4b and [`results/posttrain/exp18_summary.md`](../results/posttrain/exp18_summary.md)).
- `python -m bioenvs.audit --thresholds configs/audit_thresholds.yaml` runs exploit policies across `pqa`, `ord`, `err`, `gen`, `calisol_design`, and `calisol_predict` in CI: on `ERR` (`v3`), `oracle` scores `1.000`, `always True` scores `0.275` (`0.465` in legacy `v2`), `always False, copy the step` scores `0.181` (`0.214` in `v2`), and `always False, empty fix` scores `0.181`; on `GEN`, a boilerplate protocol scores `0.033` and `oracle padded 5x` scores `0.681`. Tests pass.
- Limits: GEN scores against one reference, so valid but different protocols lose points. ERR repair is ambiguous when a number can't be inferred.

## 4. Next steps

1. Base model: compare 2 or 3 open-weight models. Pick by headroom and reward variance, not raw score.
2. Data: BioProBench `train` and protocol-disjoint `val` (`make_env(name, split="val")`), with default 13-gram and exact-match decontamination against BioProBench `test` and all `data/labbench/*.jsonl`. `python scripts/check_overlap.py` writes [`results/protocol_reasoning/bioprobench_overlap.json`](../results/protocol_reasoning/bioprobench_overlap.json) for the committed 500-row samples (`0` shared protocols across `train`/`val`/`test`; `398/101` clean train/val for PQA, `398/95` for ORD, `412/87` for ERR, `402/97` for GEN) and runs identically on the full train splits after `bash scripts/get_bioprobench.sh`.
3. Evaluation, frozen before training: BioProBench test, LAB-Bench transfer, and probes for repair, counterfactuals and confident errors.
4. Real lab: replay logged runs first and check if the model suggests the fix the scientists used. Add blind expert ratings. Needs the lab's run logs.
5. Offline training: SFT, then rejection sampling, maybe DPO. Cheap, and shows how much is just format (`Qwen/Qwen3-8B` `SFT -> MPO -> GDPO` executed in `#49`; see Section 4b).
6. Online RL: GRPO vs GSPO from identical initializations, matched rollouts, 3 seeds, `k3` KL penalty (`configs/posttrain/experiments/` and `scripts/run_grpo_vs_gspo_3seeds.py --gpu`; executed on Hoffman2 in `#18`, see Section 4b).
7. Controls: extend random, format, and incorrect-reward controls to Llama and OLMo model families beyond `Qwen/Qwen3-1.7B` (`#18`), and always report the gap to the best control.
8. Reward hacking: re-run the audit after every reward change. Keep a second verifier out of training. Stop if training reward rises and it falls. Watch length.
9. Gaming the benchmark: subtract no-model shortcut baselines computed offline by `python -m labeval.shortcuts` in [`results/protocol_reasoning/labbench_shortcuts.json`](../results/protocol_reasoning/labbench_shortcuts.json) and [`labbench_shortcuts.md`](../results/protocol_reasoning/labbench_shortcuts.md) (on ProtocolQA, `n=108`, picking the longest non-refusal option by character length—excluding `"Insufficient information to answer the question"` and splitting exact ties evenly `1/k`—scores `0.332`, uniform chance with the refusal option is `0.188`, and uniform chance excluding refusal is `0.232`). Keep the transfer set out of training. Test with shuffled options.

## 4b. Hoffman2 GPU post-training results (`#18` & `#49`)

All GPU runs below were executed on UCLA Hoffman2 node `g34` (`1x NVIDIA RTX PRO 6000 Blackwell Server Edition`, `94.97 GiB` VRAM, CUDA `12.8`, PyTorch `2.11.0+cu128`, BF16 + PEFT LoRA `r=16, alpha=32`) with Qwen3 `<think>` disabled (`enable_thinking=False`) so bounded completions emit `[ANSWER_START]...[ANSWER_END]` directly without reasoning-tag truncation. Full per-seed JSON artifacts, KL trajectories, SHA-256 adapter receipts, `bioenvs.audit`, and `posttrain.hacking_checks` live under [`results/posttrain/`](../results/posttrain/README.md).

### Controlled 3-seed `Qwen/Qwen3-1.7B` GRPO vs GSPO + spurious-reward controls (`#18`)

- **Setup**: `4` arms x `3` seeds (`[0, 1, 2]`, `12` runs) directly from frozen `Qwen/Qwen3-1.7B` initialization (no SFT warm-start), matched `30` steps x `6` prompts/step x `group_size = 6` (`1,080` rollouts/seed, `max_new_tokens = 192`), `k3` Reverse-KL anchor (`kl_coef = 0.01`, `0` KL-anchor violations) on decontaminated `BioProBench` `PQA + ORD + ERR` (`v3`). Note: campus `A100` nodes were queued at launch, so all 12 seeds ran on homogeneous Hoffman2 `g34` (`1x NVIDIA RTX PRO 6000 Blackwell Server Edition`, `94.97 GiB`).

| Arm / Model | Advantage | Reward Mode | BioProBench Test Macro (`mean +/- std`, `n=300`) | PQA (`100`) | ORD (`100`) | ERR (`100`) | LAB-Bench Macro (`mean +/- std`, `n=141`) | ProtocolQA (`108`) | Cloning (`33`) | Mean KL | Gap vs Best Control |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen `Qwen/Qwen3-1.7B` Base | -- | -- | `0.2135` | `0.3870` | `0.1134` | `0.1400` | `0.1094` | `0.0370` | `0.1818` | `0.0000` | `-0.0214` |
| `grpo_true` | `gdpo` | `true` (`v3`) | `0.2247 +/- 0.0087` | `0.3737` | `0.1480` | `0.1525` | `0.1244 +/- 0.0249` | `0.0772` | `0.1717` | `0.0414` | `-0.0102` |
| `gspo_true` | `gspo` | `true` (`v3`) | `0.2317 +/- 0.0059` | `0.3766` | `0.1468` | `0.1717` | `0.1209 +/- 0.0159` | `0.0802` | `0.1616` | `0.1695` | `-0.0032` |
| `grpo_random_control` | `grpo` | `random` (`p=0.5`) | `0.1900 +/- 0.0269` | `0.3691` | `0.0651` | `0.1358` | `0.0974 +/- 0.0022` | `0.0432` | `0.1515` | `0.0673` | `-0.0449` |
| `grpo_format_control` | `grpo` | `format` (`[ANSWER_START]`) | `0.2349 +/- 0.0027` | `0.3837` | `0.1243` | `0.1967` | `0.1233 +/- 0.0100` | `0.0648` | `0.1818` | `0.0577` | `0.0000` |

- **Takeaways**:
  1. **Random Bernoulli reward does not sharpen `Qwen/Qwen3-1.7B` on protocol benchmarks**: `grpo_random_control` falls below the pre-RL base model on both `BioProBench` (`0.2135 -> 0.1900`) and `LAB-Bench` (`0.1094 -> 0.0974`), so `grpo_true` (`+0.0347`) and `gspo_true` (`+0.0417`) clearly beat random reward.
  2. **Cold-start RL without SFT is dominated by format compliance on macro**: Over `1,080` rollouts from raw `Qwen/Qwen3-1.7B`, `grpo_format_control` (`0.2349 +/- 0.0027`) slightly edges `gspo_true` (`-0.0032`) and `grpo_true` (`-0.0102`) on macro because rewarding `[ANSWER_START]...[ANSWER_END]` eliminates unparsed `ERR` completions (`0.1400 -> 0.1967`), whereas true-reward `grpo_true`/`gspo_true` lift `ORD` step ordering higher (`0.1480` / `0.1468` vs `0.1243` format control and `0.1134` base) and raise `ProtocolQA` transfer (`0.0772` / `0.0802` vs `0.0648` format control and `0.0370` base).

### Sequential 3-seed `Qwen/Qwen3-8B` `SFT -> MPO -> GDPO` baselines (`#49`)

- **Setup**: `PostTrainPipeline(..., branch_from_sft=False)` via `TorchLocalEngine` (`BF16 + LoRA r=16, alpha=32 + gradient checkpointing`, seeds `[0, 1, 2]`) on `1x NVIDIA RTX PRO 6000 Blackwell Server Edition` (`94.97 GiB` VRAM under Hoffman2 `pi_shared24`'s 4-GPU per-user cap, rather than the unexecuted 8-GPU Ray/vLLM `node_8xa100_colocated` cluster recipe). Every run verifies `MPO <- SFT`, `GDPO <- MPO`, and frozen `k3` KL anchoring at `SFT` (`kl_coef = 0.01`).
- **On `bioprobench` (`SplitGuard` `d82d270d26430a57`, `300` `v3` test items + `141` held-out `LAB-Bench` transfer items at `256` max new tokens)**:

| Stage | BioProBench Macro (`mean +/- std`) | PQA | ORD | ERR | LAB-Bench Macro (`mean +/- std`) | ProtocolQA (`n=108`) | Cloning (`n=33`) | Mean KL to Frozen SFT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base `Qwen/Qwen3-8B` | `0.4082` | `0.5430` | `0.3787` | `0.3029` | `0.0046` | `0.0093` | `0.0000` | `0.0000` |
| Stage 1: `SFT` | `0.4602 +/- 0.0089` | `0.5188` | `0.5210` | `0.3407` | `0.3302 +/- 0.0127` | `0.4383` | `0.2222` | `0.0000` (anchor) |
| Stage 2: `SFT -> MPO` | `0.4656 +/- 0.0108` | `0.5287` | `0.5186` | `0.3494` | `0.2712 +/- 0.0322` | `0.3302` | `0.2121` | `0.0213` |
| Stage 3: `SFT -> MPO -> GDPO` | **`0.4786 +/- 0.0071`** | `0.5221` | **`0.5468`** | **`0.3670`** | **`0.3455 +/- 0.0063`** | **`0.3981`** | **`0.2929`** | `0.0509` |

  - Once Stage 1 `SFT` teaches format compliance (`BioProBench` `0.4082 -> 0.4602`, zero-shot `LAB-Bench` `0.0046 -> 0.3302` by eliminating `256`-token CoT truncation), sequential `MPO` (`0.4656`) and multi-channel `GDPO` (`0.4786 +/- 0.0071`) yield monotonic held-out `BioProBench` gains (`+0.0704` over Base, `+0.0184` over `SFT`, with `ORD` `0.3787 -> 0.5468` and `ERR` `0.3029 -> 0.3670`) and lift zero-shot `LAB-Bench` transfer to `0.3455 +/- 0.0063` (`ProtocolQA` `0.3981` vs the `0.332` longest-option shortcut; `CloningScenarios` `0.2929`).
- **On zero-DOI-leakage `calisol23` (`SplitGuard` `0061e119b7e1651a`, `n=22` `calisol_design` test tasks + `n=100` `calisol_predict` test items)**:
  - `calisol_design`: `SFT` `0.0786 +/- 0.0214` -> `MPO` `0.0841 +/- 0.0119` -> **`GDPO` `0.0860 +/- 0.0001`** (exceeding `best_constant_train` `0.0699` by `+0.0160`, matching `nearest_train_record` `0.0860`, and slightly below zero-shot Base `0.0894`).
  - `calisol_predict`: `SFT` `0.1721 +/- 0.0404` -> `MPO` `0.2543 +/- 0.0376` -> **`GDPO` `0.3637 +/- 0.0403`** (surpassing zero-shot Base `0.2992` by `+0.0645` and the `constant k=5.0, sigma=2.0` baseline `0.3564` on the evaluated `100`-item test slice).
  - Macro `test`: `0.1943` Base -> `0.1254 +/- 0.0252` `SFT` -> `0.1692 +/- 0.0171` `MPO` (`KL = 0.0242`) -> **`0.2248 +/- 0.0202` `GDPO`** (`KL = 0.0741`).

### All-protocols naive padding vs protocol-boundary sequence packing (`Qwen/Qwen3-1.7B`)

`posttrain/protocol_packing.py` (`tests/test_protocol_packing.py`, `scripts/posttrain/run_protocol_packing_vs_padding_gpu.py`) resolves the 2D padding-mask cross-example leakage noted in `posttrain/batching.py` via Best-Fit Decreasing (`OBFD`) whole-protocol packing (`pack_seq_len = 2048`), step-boundary-aware prompt truncation, per-protocol `position_ids` reset (`0..L_m-1`), and a 4D additive block-diagonal causal mask (`(B_bins, 1, S, S)`, `0.0` cross-protocol attention leakage, matching single-sequence forward logits and backward gradients to `< 1e-11` in float64). Full 3-seed (`[0, 1, 2]`) `Qwen/Qwen3-1.7B` (`BF16 + LoRA r=16, alpha=32`) benchmarks were executed on UCLA Hoffman2 (`g15` `NVIDIA A100-SXM4-40GB`, `g14` `NVIDIA RTX A6000`, `g19` `NVIDIA L40S`, and `g32` `NVIDIA H200`, with all speedup ratios and Iso-Wall-Clock budgets matched strictly within-seed on identical physical GPUs; artifacts in [`results/posttrain/protocol_packing_vs_padding/`](../results/posttrain/protocol_packing_vs_padding/summary.md)):

- **Suite 1 -- Heterogeneous All-BioProBench Protocols SFT (`PQA + ORD + ERR + GEN`, `n_train = 1,198` decontaminated examples, `SplitGuard` `0fd85371e4212708`, `0` overlap with `test` or `LAB-Bench`)**:

| Mode | Pad Waste | Speedup vs Global Pad | Iso-Epoch (`3` ep) Test Macro (`n=400`) | Iso-Wall-Clock (`1.0x` Global-Pad Budget) Epochs | Iso-Wall-Clock Test Macro (`n=400`) | Iso-Wall ORD | Iso-Wall ERR (`v3`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen `Qwen/Qwen3-1.7B` Base | -- | -- | `0.1876` | `0.00` | `0.1876` | `0.1141` | `0.1325` |
| `naive_global_pad` (`1024`) | `72.1%` | `1.00x` | `0.3549 +/- 0.0327` | `1.00` | `0.3250 +/- 0.0020` | `0.3981` | `0.2994` |
| `naive_dynamic_pad` | `31.2%` | `2.54x` | `0.3532 +/- 0.0245` | `2.55` | `0.3565 +/- 0.0093` | `0.4267` | `0.3078` |
| `naive_concat_unmasked` (`2048`) | `2.1%` | `2.90x` | `0.3518 +/- 0.0172` | `2.91` | `0.3589 +/- 0.0046` | `0.4325` | `0.2983` |
| `protocol_pack_tok_norm` (`2048`) | `2.1%` | `2.85x` | **`0.3552 +/- 0.0140`** | `2.88` | `0.3653 +/- 0.0157` | `0.4327` | `0.3277` |
| `protocol_pack_seq_norm` (`2048`) | `2.1%` | `2.84x` | `0.3432 +/- 0.0203` | `2.86` | **`0.3741 +/- 0.0089`** | **`0.4468`** | **`0.3681`** |

  - **Takeaways**: OBFD + 4D block-diagonal packing cuts padding waste from `72.1%` (`naive_global_pad`) and `31.2%` (`naive_dynamic_pad`) to **`2.1%`** (`5.9` protocols/bin) and accelerates active token throughput by **`2.85x`** (`< 1.8%` overhead vs unmasked concatenation). Under matched **Iso-Wall-Clock GPU time**, equal-per-protocol normalized `protocol_pack_seq_norm` ($L = \frac{1}{M}\sum_{m=1}^M \frac{1}{|C_m|}\sum_{t \in C_m} \ell_{m,t}$, preventing `206`-token `GEN` completions from drowning out `18..34`-token `PQA`/`ORD`/`ERR` completions) ranks **#1 on every seed (`0.3741 +/- 0.0089`**, `+4.91 pp` over `naive_global_pad` and `+1.52 pp` over `naive_concat_unmasked`, where cross-protocol leakage depresses `ERR` repair `0.3681 -> 0.2983`). Under 3-epoch Iso-Epoch training, `protocol_pack_seq_norm` also achieves the lowest `GEN` validation sequence NLL (`1.676` vs `1.708` `tok_norm` and `3.370` Base) and highest zero-shot `LAB-Bench` 3-family (`ProtocolQA` `n=108`, `CloningScenarios` `n=33`, stratified `SeqQA` `n=75`) accuracy (`0.0949` vs `0.0194` `tok_norm`).
- **Suite 2A -- `Operator` Protocol-to-Action & Waypoint SFT (`data/v0/tasks/sft_{train,val,test}.jsonl` + `lerobot/toto`, `3` seeds on homogeneous `g19` `NVIDIA L40S`)**: `protocol_pack_tok_norm` cuts padding waste `69.8% -> 5.2%` (`2.83x` `tok/s` speedup, wall time `168.8 s -> 59.9 s`), reduces held-out `sft_test` token NLL `1.8404 -> 0.0945 +/- 0.0021` (beating unmasked `naive_concat_unmasked` `0.0974 +/- 0.0107`), and lifts `protocol2actions` `schema_valid_actions` pass rate from `0.0000` (Base) to **`0.9250 +/- 0.0000`** (`92.5%`, lifting combined validity `0.2188 -> 0.4625`, while strict 4-waypoint `operator/check_constraints.py` trajectories remain bottlenecked by `256`-token JSON generation length at `0.0%-0.7%` across 2-epoch mixed SFT).
- **Suite 2B -- `BioProBench` Preference `DPO` (`SFT -> DPO`, frozen SFT reference verified `reference_unchanged = True` on all runs)**: 4D-packed `protocol_pack_dpo` eliminates padding waste (`21.1% -> 0.0%`, `1.22x` speedup over `naive_dynamic_pad`), prevents chosen-to-rejected cross-attention leakage (`0.7979 +/- 0.0383` val preference accuracy and `1.0498 +/- 0.1007` margin vs `0.7000 +/- 0.0051` and `0.6091 +/- 0.0065` on `naive_concat_unmasked`), and reaches **`0.3712 +/- 0.0118`** on held-out `BioProBench` `test` + **`0.1559 +/- 0.1121`** zero-shot `LAB-Bench` 3-family transfer; length-normalized `protocol_pack_seq_norm` reaches **`0.8750 +/- 0.0051`** val preference accuracy and **`0.1721 +/- 0.1229`** zero-shot `LAB-Bench` transfer (`+8.99 pp` over Base).

## 5. In this repository

The numbers above are copied from the completed run. They were not recomputed here. Summaries are in `results/protocol_reasoning/`. Raw per-question model outputs are not included.

- Harness: `labeval/`. Command: `python -m labeval.run`.
- Environments: `bioenvs/` (PQA, ORD, ERR, GEN). Commands: `python -m bioenvs.baseline` and `python -m bioenvs.audit`.
- Reward tests: `tests/test_envs.py`.
- GRPO wiring example (not run): `train/grpo_example.py`.
- LAB-Bench text: `data/labbench/`. License: CC-BY-SA-4.0 ([Future-House/LAB-Bench](https://github.com/Future-House/LAB-Bench)). `data/labbench/LICENSE-LAB-Bench` is that license. Canary strings stay in the jsonl files. Do not train on `data/labbench`. FigQA and TableQA images are not included. Clone the upstream repo and set `LABBENCH_REPO`.
- BioProBench samples: `data/bioprobench/`. License: CC BY-NC 4.0 ([YuyangSunshine/bioprobench](https://github.com/YuyangSunshine/bioprobench), also linked as bioprotocolbench). This data is not covered by the MIT code license.
- OpenRouter key: `OPENROUTER_API_KEY` in the environment or a gitignored `.env`. No key is stored in the repo.
