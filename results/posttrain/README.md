# Post-Training GPU Results (`results/posttrain/`)

**Status: COMPLETED on a university GPU cluster (`1x NVIDIA RTX PRO 6000 Blackwell Server Edition`, `94.97 GiB` VRAM, BF16 + PEFT LoRA `r=16, alpha=32`).**

Multi-gigabyte `.pt` adapter weights were written outside git to scratch storage (`/u/scratch/y/yaniguan/autolab_gpu/tmp/posttrain*/`) and never committed; every per-seed JSON and `lineage_manifest.json` records SHA-256 digests, parameter norms, and `peft_config` receipts alongside `common/run_meta.py` provenance, `SplitGuard` holdout signatures, `bioenvs.audit`, and `posttrain.hacking_checks`.

---

## 1. Issue `#18`: 3-Seed `Qwen/Qwen3-1.7B` GRPO vs GSPO + Spurious-Reward Controls

- **Runner**: `python scripts/run_grpo_vs_gspo_3seeds.py --gpu`
- **Artifacts**: [`exp18_summary.md`](exp18_summary.md), [`exp18_summary.json`](exp18_summary.json), [`exp18_base_eval.json`](exp18_base_eval.json), and `exp18_{grpo_true,gspo_true,grpo_random_control,grpo_format_control}_seed{0,1,2}.json` (`12` runs).
- **Hardware & Note**: Executed on a university GPU cluster (`1x NVIDIA RTX PRO 6000 Blackwell Server Edition`, `94.97 GiB` VRAM, CUDA `12.8`, PyTorch `2.11.0+cu128`; campus `A100` nodes were queued at launch).
- **Matched Protocol**: Identical per-seed `Qwen/Qwen3-1.7B` BF16 + LoRA (`r=16, alpha=32`) initialization across all 4 arms, frozen base `k3` Reverse-KL reference (`kl_coef = 0.01`, `0` KL-anchor violations), `30` steps x `6` prompts/step x `group_size = 6` (`1,080` rollouts/seed, `max_new_tokens = 192`, `enable_thinking = False`), trained on decontaminated `BioProBench` `PQA + ORD + ERR` (`v3`).
- **Frozen Pre-RL `Qwen/Qwen3-1.7B` Base**:
  - `BioProBench` `test` (`300` items: `100 PQA + 100 ORD + 100 ERR`, `v3`): Macro **`0.2135`** (`PQA 0.3870`, `ORD 0.1134`, `ERR 0.1400`)
  - Zero-shot `LAB-Bench` transfer (`141` items: `108 ProtocolQA + 33 CloningScenarios`): Macro **`0.1094`** (`ProtocolQA 0.0370`, `CloningScenarios 0.1818`)

| Arm | Advantage | Reward Mode | Seeds | BioProBench Test Macro (`mean +/- std`) | PQA Test | ORD Test | ERR Test | LAB-Bench Transfer Macro (`mean +/- std`) | ProtocolQA | CloningScenarios | Mean KL to Frozen Ref | Test Gap vs Best Control |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `grpo_true` | `gdpo` | `true` (`v3`) | `[0, 1, 2]` | `0.2247 +/- 0.0087` | `0.3737` | `0.1480` | `0.1525` | `0.1244 +/- 0.0249` | `0.0772` | `0.1717` | `0.0414` | `-0.0102` |
| `gspo_true` | `gspo` | `true` (`v3`) | `[0, 1, 2]` | `0.2317 +/- 0.0059` | `0.3766` | `0.1468` | `0.1717` | `0.1209 +/- 0.0159` | `0.0802` | `0.1616` | `0.1695` | `-0.0032` |
| `grpo_random_control` | `grpo` | `random` (`p=0.5`) | `[0, 1, 2]` | `0.1900 +/- 0.0269` | `0.3691` | `0.0651` | `0.1358` | `0.0974 +/- 0.0022` | `0.0432` | `0.1515` | `0.0673` | `-0.0449` |
| `grpo_format_control` | `grpo` | `format` (`[ANSWER_START]`) | `[0, 1, 2]` | `0.2349 +/- 0.0027` | `0.3837` | `0.1243` | `0.1967` | `0.1233 +/- 0.0100` | `0.0648` | `0.1818` | `0.0577` | `0.0000` |

**Key Findings (`#18`)**:
1. **No spurious random-reward boost on `Qwen3-1.7B`**: Unlike Shao et al.'s `Qwen2.5-Math-7B` MATH-500 observation, Bernoulli random reward (`grpo_random_control`) *degrades* held-out `BioProBench` macro below the pre-RL base (`0.2135 -> 0.1900`, `-0.0235`) and drops `LAB-Bench` transfer (`0.1094 -> 0.0974`). Both `grpo_true` (`+0.0347`) and `gspo_true` (`+0.0417`) clearly beat random reward.
2. **Cold-start RL without SFT is dominated by format compliance on macro**: On `1,080` cold-start rollouts directly from base `Qwen/Qwen3-1.7B` (no Stage 1 SFT warm-start), `grpo_format_control` reaches `0.2349 +/- 0.0027` macro (`gap_to_best_control = -0.0032` for `gspo_true` and `-0.0102` for `grpo_true`) by teaching reliable `[ANSWER_START]...[ANSWER_END]` span emission on `ERR` (`0.1400 -> 0.1967`), whereas true-reward `grpo_true`/`gspo_true` achieve higher `ORD` step-ordering accuracy (`0.1480` / `0.1468` vs `0.1243` format control and `0.1134` base) and higher `ProtocolQA` transfer (`0.0772` / `0.0802` vs `0.0648` format control and `0.0370` base).
3. **`GSPO` vs `GRPO/GDPO`**: Sequence-level geometric-mean importance ratios (`gspo_true`, `0.2317 +/- 0.0059`) edge token-level `grpo_true` (`0.2247 +/- 0.0087`) by `+0.0070` on `BioProBench` macro at higher sequence KL (`0.1695` vs `0.0414`).

---

## 2. Issue `#49`: 3-Seed `Qwen/Qwen3-8B` Sequential `SFT -> MPO -> GDPO` Baselines

- **Runner**: `python scripts/posttrain/run_qwen3_8b_sequential_3seeds.py --corpora calisol23 bioprobench --seeds 0 1 2`
- **Pipeline**: `PostTrainPipeline(..., branch_from_sft=False)` via `TorchLocalEngine` (`BF16 + LoRA r=16, alpha=32 + gradient checkpointing`). Every seed verifies `all_handoff_invariants_verified == True`: Stage 2 `MPO` (`DPO + BCO + SFT`) initializes weights from Stage 1 `SFT`, and Stage 3 `GDPO` initializes actor weights from `MPO` while keeping its `k3` Reverse-KL reference (`kl_coef = 0.01`) frozen at Stage 1 `SFT`.
- **Hardware & Cluster Profile Note**: Executed on a university GPU cluster (`1x NVIDIA RTX PRO 6000 Blackwell Server Edition`, `94.97 GiB` VRAM) under a 4-GPU per-user cap, rather than the 8-GPU Ray/vLLM `node_8xa100_colocated` cluster recipe (which remains config/contract-validated on CPU against `yaniguan/RL @ a7299bc`).

### 2a. `calisol23` Zero-DOI-Leakage Electrolyte Design & Prediction ([`qwen3_8b_sft_mpo_gdpo_calisol23/summary.md`](qwen3_8b_sft_mpo_gdpo_calisol23/summary.md))
- `SplitGuard` signature: `0061e119b7e1651a` (`0` cross-split publication DOIs; `n=22` `calisol_design` test tasks, `n=100` `calisol_predict` test items).

| Stage / Baseline | `calisol_design` Test | `calisol_predict` Test | Macro Test | Mean KL to Frozen SFT |
|---|---:|---:|---:|---:|
| `best_constant_train` (lookup baseline) | `0.0699` | -- | -- | -- |
| `nearest_train_record` (lookup baseline) | `0.0860` | -- | -- | -- |
| `constant k=5.0, sigma=2.0` (baseline, `n=100`) | -- | `0.3564` | -- | -- |
| Base `Qwen/Qwen3-8B` (zero-shot) | `0.0894` | `0.2992` | `0.1943` | `0.0000` |
| Stage 1: `SFT` | `0.0786 +/- 0.0214` | `0.1721 +/- 0.0404` | `0.1254 +/- 0.0252` | `0.0000` (anchor) |
| Stage 2: `SFT -> MPO` | `0.0841 +/- 0.0119` | `0.2543 +/- 0.0376` | `0.1692 +/- 0.0171` | `0.0242` |
| Stage 3: `SFT -> MPO -> GDPO` | `0.0860 +/- 0.0001` | **`0.3637 +/- 0.0403`** | **`0.2248 +/- 0.0202`** | `0.0741` |

### 2b. `bioprobench` Protocol Reasoning & Zero-Shot `LAB-Bench` Transfer ([`qwen3_8b_sft_mpo_gdpo_bioprobench/summary.md`](qwen3_8b_sft_mpo_gdpo_bioprobench/summary.md))
- `SplitGuard` signature: `d82d270d26430a57` (`300` `BioProBench` `v3` test items + `141` held-out `LAB-Bench` `ProtocolQA` & `CloningScenarios` items at `256` max new tokens).

| Stage | BioProBench Macro (`mean +/- std`) | PQA Test | ORD Test | ERR Test | LAB-Bench Macro (`mean +/- std`) | ProtocolQA (`n=108`) | CloningScenarios (`n=33`) | Mean KL to Frozen SFT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base `Qwen/Qwen3-8B` (zero-shot) | `0.4082` | `0.5430` | `0.3787` | `0.3029` | `0.0046` | `0.0093` | `0.0000` | `0.0000` |
| Stage 1: `SFT` | `0.4602 +/- 0.0089` | `0.5188` | `0.5210` | `0.3407` | `0.3302 +/- 0.0127` | `0.4383` | `0.2222` | `0.0000` (anchor) |
| Stage 2: `SFT -> MPO` | `0.4656 +/- 0.0108` | `0.5287` | `0.5186` | `0.3494` | `0.2712 +/- 0.0322` | `0.3302` | `0.2121` | `0.0213` |
| Stage 3: `SFT -> MPO -> GDPO` | **`0.4786 +/- 0.0071`** | `0.5221` | **`0.5468`** | **`0.3670`** | **`0.3455 +/- 0.0063`** | **`0.3981`** | **`0.2929`** | `0.0509` |

---

## 3. Issue `#89` / `B11`: 3-Seed `Qwen/Qwen3-1.7B` Interleaved `protocol-trajectory/v1` Varlen SFT -> GDPO (`1792`-Token Budget)

- **Artifacts**: [`interleaved_varlen_operator_a6000_b11/B11_RESULTS.md`](interleaved_varlen_operator_a6000_b11/B11_RESULTS.md), `summary.json`, `seed_{0,1,2}_report.json`, and `reeval_sft_1792/`.
- **Summary**: Completed on `1x NVIDIA RTX A6000` (`seeds = [0, 1, 2]`, `0 / 36` test oracles truncated at `1792` tokens; p50 `619`, p95 `1629`, max `1719`). Varlen `cu_seqlens` packing achieved `99.15%` efficiency (`1.87x` speedup vs padded, `0.0` leakage). At matched `1792`-token evaluation, strict `check_trajectory` pass rate was `0.0185` (padded SFT), `0.0000` (varlen SFT), and `0.0185` (GDPO, with non-empty 20-step GDPO curves and KL `0.0027 +/- 0.0004`), cleanly triggering `#89`'s `< 0.05` SFT kill criterion on the verbose 3-protocol schedule format at `140` training trajectories.
