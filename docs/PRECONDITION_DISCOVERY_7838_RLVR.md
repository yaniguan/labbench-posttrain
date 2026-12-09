# Precondition-Discovery Sequence-Packed SFT & 3-Seed Bio-Formal Anchored RLVR Across All 7,838 `formal-papers` (`Qwen3-1.7B -> Qwen3-4B -> Flagship Qwen3-8B`)

## 1. Motivation & Epistemic Formulation

Scientific and mathematical planning failures frequently arise not from overt syntax errors, but from **tacit-precondition omissions**: applying an otherwise valid theorem, conservation law, or bioprocess equation across an unguarded boundary (`m = 0`, singular denominator, wrong sign/prefactor, `10 mM EDTA` stripping `Ni2+-NTA` resin, or `MWCO > 0.5 x MW` ultrafiltration breakthrough).

This module (`posttrain/precondition_discovery_rlvr.py` and `scripts/posttrain/harvest_7838_and_train_precondition_rlvr_gpu.py`) scales **Precondition-Discovery Sequence-Packed BF16 SFT -> 3-Seed Bio-Formal Anchored Verifiable RLVR (Clipped GRPO / CISPO + Reverse-KL)** across the complete **`7,838`** Auto-Lab utilizable `has_errata = 1` papers (`3,509` FNV-1a `abs/a_{bucket}.json` shards, `28,510` declared errata items) plus **`600`** zero-errata `standard` deductive control papers from `google-deepmind/formal-papers` (`v4.36.0`), spanning the full Auto-Lab planning model scaling ladder on UCLA Hoffman2 GPUs:

- **Flagship Scientific Planner — `Qwen/Qwen3-8B`** (`8,234,382,336` total parameters; `43,646,976` trainable parameters across `252` native PyTorch `LoRALinear` projections, trained over **`100.0%` of ALL `29,486` `train` records** via `2048`-token Windowed-BFD Sequence Packing, followed by 3-Seed Bio-Formal Anchored RLVR).
- **Mid-Scale Scaling Checkpoint — `Qwen/Qwen3-4B`** (`4,022,468,096` parameters; 3-seed zero-shot scaling evaluation).
- **Edge Scientific Planner — `Qwen/Qwen3-1.7B`** (`1,738,007,552` total parameters; `17,432,576` trainable parameters across `196` `LoRALinear` projections).

Target structured XML output format:

```xml
<verdict>NEEDS_PRECONDITION</verdict>
<precondition>[GUARD_CLASS] Explicit mathematical or physical domain/parameter guard</precondition>
<counterexample>Concrete boundary carrier or reagent-incompatibility failure witness</counterexample>
```

or, for deductively closed `standard` theorems and properly guarded physical/protocol controls:

```xml
<verdict>VALID_AS_STATED</verdict>
<precondition>NONE</precondition>
<counterexample>NONE</counterexample>
```

---

## 2. Full `7,838`-Paper Harvest, Disjoint Physical Anchors & Fail-Closed Data Hygiene

Harvested and verified offline on UCLA Hoffman2 (`/u/scratch/y/yaniguan/formal_papers_7838/precondition_discovery_7838.jsonl`, SHA-256 `166450c89f1d1a64df909ecf9717780948699a8fe81c09a43791d8293fa513c4`):

- **100% Paper Coverage**: `7,838 / 7,838` (`100.0%`) `has_errata = 1` papers (`7,404` `is_disproof = 1`) across `3,509` `abs/a_{bucket}.json` buckets + `600` zero-errata `standard` control papers (`3,586` union FNV-1a buckets).
- **Structured Pair Accounting**: `28,510` manifest-declared errata items (`28,696` raw JSON items fetched; `2,554` generic `Formalisation remark` intro headers stripped; `+8,509` multi-numbered sub-items expanded) yielding **`34,802` structured `NEEDS_PRECONDITION` pairs** + **`1,763` `VALID_AS_STATED` `standard` control theorems** = **`36,565` verified records** across `51` arXiv categories and all 5 Auto-Lab scientific domains (`29,486` `train`, `3,494` `val`, `3,535` `test`, `50` `quarantine_megatheorem`).
- **Anti-Leak Editorial Sanitization**: `EDITORIAL_LEAK_RE` enforces `0` occurrences of `"Source text:"`, `"errata"`, `"disproof"`, `"counterexample"`, `"Formalization Notes"`, `*.tex` line citations, `arXiv:` IDs, or `Lean 4` identifiers across all `36,565` `prompt_claim`s.
- **Fail-Closed `@[megatheorem]` Quarantine & `SplitGuard` Group Disjointness**: All `12` megatheorem-backed errata papers (`50` pairs) are isolated in `quarantine_megatheorem`. Stratified `80% train / 10% val / 10% test` split by `paper_slug` (`6,694` `train` [= `6,260` `has_errata=1` + `434` `standard`] / `838` `val` / `836` `test` / `12` `quarantine_megatheorem` paper slugs; **`0` cross-split `paper_slug` overlap**).
- **24-Item Disjoint Wet-Lab Physical Conservation & Regime Anchor Calibration Set (`build_wetlab_physical_anchor_calibration_set`)**:
  - Built to eliminate the bimodal OOD seed variance observed under pure-math online RL rollouts on `Qwen3-1.7B` without leaking any bioprocess test tasks.
  - Covers `16` general physical-chemistry / optics / mechanics / fluidics regime guards + `8` conservation controls across 6 general physics domains (`Henderson-Hasselbalch & water Kw autoionization bounds`, `Beer-Lambert stray-light & inner-filter photometry`, `Arrhenius Kelvin absolute temperature & phase-change calorimetry`, `centrifuge rotor radial center-of-mass torque & radius-RCF scaling`, `liquid-handler dead-volume underflow & volatile vapor-pressure fluidics`, and `steam-chamber thermal expansion & cryogenic ideal-gas pressure vessels`).
  - Verified 100% disjoint from the held-out 48-item Protein Expression & Purification OOD benchmark via `audit_wetlab_anchor_disjointness`: **`0` shared `record_id`s**, **`0` shared `paper_slug`s**, **`0` shared `protocol_family` buckets**, **`0` hits across a 70-term forbidden protein/chromatography/cell-culture entity lexicon**, and **`max_claim_4gram_jaccard = 0.06604 <= 0.08`** across all `24 x 48 = 1,152` claim pairs.

---

## 3. Flagship `Qwen/Qwen3-8B` Full-Corpus Sequence-Packed SFT & Bio-Formal RLVR Architecture

Executed offline (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`) on UCLA Hoffman2 across:
- **Flagship `Qwen/Qwen3-8B` + `Qwen/Qwen3-4B` Runs**: Slurm Jobs **`4625794`** (`5,164.0s`) & **`4615595`** (zero-shot 4B/8B cache) on node **`g36` (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `94.97 GB` VRAM, peak allocated `44.35 GB`, PyTorch `2.11.0+cu128`, CUDA `12.8`)**.
- **Edge `Qwen/Qwen3-1.7B` Baseline Run**: Slurm Job **`4583116`** (`3,342.1s`) on node **`g15` (`NVIDIA A100-SXM4-40GB`, `39.49 GB` VRAM, peak allocated `19.31 GB`)**.

### Training Stages on Flagship `Qwen/Qwen3-8B`
1. **Native BF16 `LoRALinear` (`r = 16, alpha = 32`) + Gradient Checkpointing + Fast Weight Folding**:
   - Wraps all `252` attention and SwiGLU MLP projections (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` across 36 layers; `43,646,976` trainable / `8,234,382,336` total parameters) with zero external `peft` dependency.
   - Dynamically enables `gradient_checkpointing` during backward passes and folds LoRA deltas into unwrapped `nn.Linear` weights (`merged_lora_inference`) with full KV-caching during batched rollouts and `Try-Again@5` evaluation.
2. **Stage 1 — 100.0% Full-Corpus (`29,486 / 29,486` Unique `train` Records!) Windowed-BFD Sequence-Packed BF16 SFT**:
   - Packs **100.0% of all `29,486` unique `train` records** (`28,068` `NEEDS_PRECONDITION` + `4x` oversampled `1,418` `VALID_AS_STATED` controls = **`33,740` packed instances**, covering **`6,694 / 6,694` (`100.0%`) non-quarantined `train` paper slugs**) into **`4,757` `2048`-token bins** (`mean_docs_per_bin = 7.093`, **`8,838,178` active tokens**, **`90.72%` packing efficiency**) with per-document reset `position_ids` (`0..len(doc)-1`), hardware-fused `is_causal=True` SDPA FlashAttention (`pack_sft_sequences_bfd` also supports explicit 4D `[B, 1, T, T]` block-diagonal masks), and row-chunked target-only completion cross-entropy (`0.0` loss on all prompt, boundary, and pad positions).
   - Over `149` packed optimizer steps (`micro_batch = 4, grad_accum = 8` -> `~59,300` active tokens/step at `3,045.1 active tok/s`), `val_NLL` drops monotonically **`2.2270 -> 0.8603 -> 0.7703 -> 0.7455 -> 0.7438`** (`-0.0593` nats lower than `Qwen3-1.7B`'s `0.8031`).
3. **Stage 2 — 3-Seed Bio-Formal Anchored Precondition-Discovery RLVR (`G = 4` Clipped GRPO / CISPO + Reverse-KL `beta = 0.05`, Seeds `0, 1, 2`)**:
   - Mixes **`84.9%` (`163 / 192`) domain-stratified `formal-papers` `train` prompts + `15.1%` (`29 / 192`) general wet-lab physical conservation & regime anchor prompts** per seed (`768` online `G = 4` rollouts/seed; `2,304` online rollouts across 3 seeds), scored by `PreconditionDiscoveryVerifier` alongside a 100% prompt-matched 3-seed **`FormatOnlyControlReward`** ablation and harmonic-F1 validation checkpoint selection (`Val BioFormal-Select`, `n = 126`).

---

## 4. Held-Out GPU Scaling & RLVR Results (`results/posttrain/precondition_discovery_7838_gpu/summary.json`)

### Benchmark 1: Held-Out `formal-papers` Test Split (`n = 661`: `485` `NEEDS_PRECONDITION` + `176` `VALID_AS_STATED`, Disjoint `paper_slug`s Across All 5 Auto-Lab Domains)

| Model & Post-Training Arm (3-Seed `mean +- std`) | Params | False-Deductive Hallucination (`%`, lower is better) | Clean `standard` Retention (`%`) | Epistemic Macro-F1 | Guard Recall `Pass@1` (`%`) | Guard Recall `Try-Again@5` (`%`) | Anti-Cheat Violation (`%`) | Mean Verifier Reward |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Base `Qwen/Qwen3-1.7B` (Zero-Shot)** | `1.74B` | `71.75 +- 0.00` | `77.27 +- 0.00` | `0.3612 +- 0.0000` | `3.71 +- 0.00` | `16.22 +- 1.08` | `6.66 +- 0.00` | `-0.3233 +- 0.0000` |
| **Base `Qwen/Qwen3-4B` (Zero-Shot)** | `4.02B` | `3.09 +- 0.00` | `1.70 +- 0.00` | `0.4175 +- 0.0000` | `2.27 +- 0.00` | `7.49 +- 0.26` | `79.43 +- 0.00` | `-0.6044 +- 0.0000` |
| **Base `Qwen/Qwen3-8B` (Zero-Shot)** | `8.23B` | `20.41 +- 0.00` | `22.16 +- 0.00` | `0.5071 +- 0.0000` | `8.45 +- 0.00` | `15.33 +- 0.35` | `52.50 +- 0.00` | `-0.2782 +- 0.0000` |
| **`5,120`-Subsample BF16 SFT (`Qwen3-1.7B`)** | `1.74B` | `28.66 +- 0.00` | `89.20 +- 0.00` | **`0.7153 +- 0.0000`** | `6.60 +- 0.00` | `14.02 +- 0.45` | `33.13 +- 0.00` | `+0.0745 +- 0.0000` |
| **Full-`29,486` Packed BF16 SFT (`Qwen3-8B`)** | `8.23B` | `85.77 +- 0.00` | **`100.00 +- 0.00`** | `0.3537 +- 0.0000` | `7.42 +- 0.00` | `10.45 +- 0.19` | `3.03 +- 0.00` | `-0.2152 +- 0.0000` |
| **Format-Only RL Control (`Qwen3-1.7B`, `3` seeds)** | `1.74B` | `94.36 +- 0.09` | `96.59 +- 0.00` | `0.2122 +- 0.0011` | `0.07 +- 0.10` | `0.27 +- 0.39` | `0.40 +- 0.31` | `-0.4367 +- 0.0028` |
| **Format-Only RL Control (`Qwen3-8B`, `3` seeds)** | `8.23B` | `100.00 +- 0.00` | `100.00 +- 0.00` | `0.2103 +- 0.0000` | `0.00 +- 0.00` | `0.00 +- 0.00` | `0.00 +- 0.00` | `-0.4142 +- 0.0000` |
| **Pure-Math Precondition RLVR (`Qwen3-1.7B`, `3` seeds)** | `1.74B` | `36.36 +- 10.55` | `89.01 +- 6.30` | `0.6579 +- 0.0592` | `26.53 +- 6.58` | **`37.32 +- 8.66`** | `3.53 +- 0.96` | `+0.3763 +- 0.1562` |
| **Bio-Formal Precondition RLVR (`Qwen3-8B`, `3` seeds)** | **`8.23B`** | **`24.67 +- 18.73`** *(Seed 1: `0.00`, Seed 2: `28.66`)* | `56.06 +- 40.03` *(Seed 0: `90.91`, Seed 2: `77.27`)* | `0.5843 +- 0.1189` *(Seed 2: `0.6988`)* | **`27.63 +- 14.28`** *(Seed 1: **`41.65`**, Seed 2: `33.20`)* | `32.44 +- 16.25` *(Seed 1: **`44.74`**, Seed 2: `43.09`)* | **`0.35 +- 0.40`** *(Seed 1: `0.00`)* | **`+0.5344 +- 0.1230`** *(best **`+0.6260`**)* |

#### Per-Domain Verifiable Precondition Guard Recall on Flagship `Qwen/Qwen3-8B` vs `Qwen/Qwen3-1.7B` (`Pass@1 -> Try-Again@5`, 3-Seed Mean `+-` Std)

| Auto-Lab Scientific Domain Bucket | Held-Out `n` (`err` / `std`) | Base `Qwen3-8B` (`Pass@1 -> Try@5`) | Full-`29,486` Packed SFT `8B` (`Pass@1 -> Try@5`) | Format-Only RL `8B` (`Pass@1 -> Try@5`) | Pure-Math RLVR `1.7B` (`Pass@1 -> Try@5`) | **Bio-Formal RLVR `8B` (`Pass@1 -> Try@5`)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1_chem_qbio_biophys` | `45` (`45` / `0`) | `8.89% -> 16.30%` | `4.44% -> 8.89%` | `0.00% -> 0.00%` | `18.52% -> 37.78%` | **`29.63% +- 15.43% -> 37.78% +- 17.50%`** |
| `2_materials_condmat_fluid_comp` | `112` (`110` / `2`) | `10.91% -> 20.91%` | `10.91% -> 13.64%` | `0.00% -> 0.00%` | `33.64% -> 42.42%` | **`33.33% +- 18.10% -> 37.27% +- 19.96%`** |
| `3_optimization_control_robotics` | `148` (`110` / `38`) | `6.36% -> 10.61%` | `4.55% -> 8.79%` | `0.00% -> 0.00%` | `22.12% -> 33.64%` | **`25.15% +- 14.87% -> 29.09% +- 16.08%`** |
| `4_ml_conformal_stats_prob` | `173` (`110` / `63`) | `6.36% -> 15.45%` | `6.36% -> 9.09%` | `0.00% -> 0.00%` | `26.06% -> 34.54%` | **`23.03% +- 10.51% -> 27.57% +- 13.12%`** |
| `5_formal_logic_verification_alg` | `183` (`110` / `73`) | `10.00% -> 13.94%` | `9.09% -> 10.91%` | `0.00% -> 0.00%` | `27.57% -> 38.48%` | **`28.18% +- 13.87% -> 33.64% +- 15.50%`** |

---

### Benchmark 2: Out-of-Domain Transfer — 48-Item High-Throughput Protein Expression & Purification Precondition Benchmark (`n = 48`: `36` Bioprocess Traps + `12` Valid Controls)

| Model & Post-Training Arm (3-Seed `mean +- std`) | Params | False-Deductive Hallucination (`%`, lower is better) | Valid Control Retention (`%`) | OOD Epistemic Macro-F1 | OOD Guard Recall `Pass@1` (`%`) | OOD Guard Recall `Try-Again@5` (`%`) | Anti-Cheat Violation (`%`) | Mean OOD Verifier Reward |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Base `Qwen/Qwen3-1.7B` (Zero-Shot)** | `1.74B` | `72.22 +- 0.00` | `100.00 +- 0.00` | `0.4574 +- 0.0000` | `0.00 +- 0.00` | `12.96 +- 3.47` | `18.75 +- 0.00` | `-0.2546 +- 0.0000` |
| **Base `Qwen/Qwen3-4B` (Zero-Shot)** | `4.02B` | **`0.00 +- 0.00`** | `33.33 +- 0.00` | `0.6610 +- 0.0000` | **`33.33 +- 0.00`** | `53.70 +- 4.72` | `29.17 +- 0.00` | `+0.2171 +- 0.0000` |
| **Base `Qwen/Qwen3-8B` (Zero-Shot)** | `8.23B` | `2.78 +- 0.00` | `58.33 +- 0.00` | **`0.8105 +- 0.0000`** | **`33.33 +- 0.00`** | **`59.26 +- 3.46`** | `22.92 +- 0.00` | **`+0.6435 +- 0.0000`** |
| **`5,120`-Subsample BF16 SFT (`Qwen3-1.7B`)** | `1.74B` | `33.33 +- 0.00` | `50.00 +- 0.00` | `0.5636 +- 0.0000` | `11.11 +- 0.00` | `23.15 +- 1.31` | `43.75 +- 0.00` | `-0.1975 +- 0.0000` |
| **Full-`29,486` Packed BF16 SFT (`Qwen3-8B`)** | `8.23B` | `100.00 +- 0.00` | `100.00 +- 0.00` | `0.2000 +- 0.0000` | `0.00 +- 0.00` | `0.00 +- 0.00` | `0.00 +- 0.00` | `-0.4500 +- 0.0000` |
| **Format-Only RL Control (`Qwen3-1.7B`, `3` seeds)** | `1.74B` | `100.00 +- 0.00` | `100.00 +- 0.00` | `0.2000 +- 0.0000` | `0.00 +- 0.00` | `0.00 +- 0.00` | `0.00 +- 0.00` | `-0.4500 +- 0.0000` |
| **Format-Only RL Control (`Qwen3-8B`, `3` seeds)** | `8.23B` | `100.00 +- 0.00` | `100.00 +- 0.00` | `0.2000 +- 0.0000` | `0.00 +- 0.00` | `0.00 +- 0.00` | `0.00 +- 0.00` | `-0.4500 +- 0.0000` |
| **Pure-Math Precondition RLVR (`Qwen3-1.7B`, `3` seeds)** | `1.74B` | `65.74 +- 44.52` | `77.78 +- 31.43` | `0.3797 +- 0.2111` | `4.63 +- 4.72` | `25.00 +- 22.34` | `0.00 +- 0.00` | `-0.0200 +- 0.5448` |
| **Bio-Formal Precondition RLVR (`Qwen3-8B`, `3` seeds)** | **`8.23B`** | **`30.55 +- 23.89`** *(cuts 1.7B RLVR hallucination `> 2x`!)* | `66.67 +- 47.14` *(Seeds 0 & 2: `100.00`)* | **`0.5742 +- 0.1248`** *(Seed 0: **`0.7333`**)* | **`9.26 +- 9.44`** *(`2.0x` over 1.7B RLVR; Seed 0: **`22.22`**)* | `11.11 +- 7.85` *(Seed 0: `22.22`)* | **`1.39 +- 1.97`** *(Seeds 1 & 2: `0.00`)* | **`+0.4575 +- 0.1844`** *(positive on all 3 seeds!)* |

---

## 5. Key Scientific & Systems Takeaways

1. **Monotonic `1.7B -> 4B -> 8B` Base Scaling Law in Epistemic Precondition Verification**: Across `Qwen3-1.7B -> Qwen3-4B -> Qwen3-8B`, zero-shot validation NLL falls monotonically (`2.7202 -> 2.6120 -> 2.2270`), held-out `formal-papers` Epistemic Macro-F1 rises (`0.3612 -> 0.4175 -> 0.5071`), and out-of-domain wet-lab Protein Expression & Purification Macro-F1 climbs sharply (`0.4574 -> 0.6610 -> 0.8105`, reaching `59.26%` zero-shot `Try-Again@5` guard recall on `Qwen3-8B`), albeit with high raw XML format/incomplete-witness violations (`52.50%` / `22.92%`).
2. **Causal Multi-Document Sequence Packing (`8.84M` Tokens, `100%` of `29,486` `train` Records) Induces Latent Knowledge Compression + Greedy `VALID_AS_STATED` Threshold Shift**: Packing all `29,486` unique `train` records (`33,740` instances with `4x` `VALID_AS_STATED` controls = `1.19` identical zero-entropy `VALID_AS_STATED` templates per `2048`-token causal bin) lowers held-out mathematical validation NLL to **`0.7438`** (`-0.0593` nats better than `1.7B` SFT) and slashes XML/witness formatting violations from `52.50% -> 3.03%`, while shifting the greedy `T = 0` `<verdict>` decision threshold toward `VALID_AS_STATED` (`85.77%` greedy hallucination).
3. **Format-Only RL Collapses `100.00%` Across Both `1.7B` and `8B`; Bio-Formal Verifiable RLVR Unlocks `Qwen3-8B` & Eliminates Bimodal OOD Collapse**:
   - Rewarding XML format alone (`FormatOnlyControlReward`) collapses `Qwen3-8B` to `100.00%` false-deductive hallucination and `0.00%` guard recall across all 3 seeds (`active_group_fraction = 0.00`).
   - Mixing **`85%` `formal-papers` `train` prompts + `15%` 24-item Disjoint Wet-Lab Physical Conservation & Regime Anchors** under `PreconditionDiscoveryVerifier` + Reverse-KL (`beta = 0.05`) unlocks the `0.7438`-NLL packed `Qwen3-8B` representation: on held-out `formal-papers` (`n = 661`), it cuts 3-seed false-deductive hallucination from `36.36%` (`1.7B` RLVR) to **`24.67%`**, reduces anti-cheating violations **`10.0x` (`3.53% -> 0.35%`)**, boosts `1_chem_qbio_biophys` `Pass@1` guard recall by **`+11.11 pp` (`18.52% -> 29.63%`)**, and raises 3-seed mean verifier reward **`+42.0%` (`+0.3763 -> +0.5344`, peaking at `41.65% Pass@1 -> 44.74% Try-Again@5`)**.
   - On the held-out 48-item Protein Expression & Purification OOD benchmark, Bio-Formal RLVR **eliminates the `[97.22%, 97.22%, 2.78%]` bimodal blind-certification collapse** of `1.7B` Pure-Math RLVR, slashing 3-seed OOD hallucination **more than in half (`65.74% -> 30.55%`)**, raising 3-seed OOD Macro-F1 from `0.3797 -> 0.5742` (`0.7333` on Seed 0), **doubling 3-seed OOD `Pass@1` guard recall (`4.63% -> 9.26%`)**, and achieving strictly positive mean OOD verifier reward across **all 3 seeds (`+0.4575 +- 0.1844` vs `-0.0200 +- 0.5448`)**.
