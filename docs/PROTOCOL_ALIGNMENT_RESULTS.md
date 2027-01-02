# Protocol IR-to-Source Alignment Results

This document records the measured results of the 3-tier protocol IR-to-source alignment cascade:

1. Deterministic span-grounding, unit-conversion, and hole-coverage layer (`src/labpt/align/`).
2. Fine-tuned small-model span-to-IR verifier (9 LoRA SFT runs across 3 Qwen model sizes x 3 seeds on Hoffman2).
3. External frontier-model adjudication audit on held-out pairs (`results/align/frontier_agreement.json`).

## 1. Small-Model Verifier SFT Sweep (9 Runs, Hoffman2)

> **Methodology & Leakage Disclosures (#100)**:
> 1. **Test-split model selection in archived sweep**: All 9 archived jobs (`5169183`–`5169271`) passed `--val "$ROOT/data/pairs_bio_test.jsonl"` rather than `pairs_bio_val.jsonl`, so model sizes and seeds were compared on the test split. `scripts/align/hoffman2/train_verifier.slurm` and `scripts/align/train_verifier.py` have since been fixed to select on `pairs_bio_val.jsonl` (with a split-leakage guard blocking `*test*` as `--val` and an optional one-shot `--test` flag). A fresh Hoffman2 GPU rerun on deduplicated `pairs_bio_{train,val,test}.jsonl` is pending GPU allocation.
> 2. **Cross-split exact-pair duplicates in archived data**: Although protocol-id hold-out had 0 overlap, `304 / 3,636` archived `pairs_bio_test.jsonl` rows verbatim matched training `(source, ir)` pairs (`75 / 1520` seed 0, `67 / 1520` seed 1, `76 / 1520` seed 2; `4.4%–5.0%` of each scored eval sample, with `71 / 63 / 72` carrying the same label as train). `scripts/align/build_mutation_set.py` now deduplicates exact `(source, ir)` pairs across splits (`train > val > test`, `0` remaining cross-split duplicates) and records dropped counts in `summary_<domains>.json`.
> 3. **Comparison against the free tier-1 deterministic baseline**: The archived table previously compared trained verifiers only against the untrained base LM (`31.1%–37.0%`). Below, **Tier-1 Det Acc** reports the cascade's own deterministic rule layer (`det_label` / `verify_pair`) on the identical `n = 1520` `pairs_bio_test.jsonl` eval samples (`seed + 1`, from the #100 audit).

All 9 archived jobs (`5169183`–`5169271`) completed on Hoffman2 (`pi_sautet` / `pi_shared`). Raw `eval.json` and `profile.json` files are stored under `results/align/verifiers/<run>/`.

| Model | Seed | Slurm Job | Base Acc | Tier-1 Det Acc | Trained Acc | Delta vs Det | Entailed Rec | Contradicted Rec | Missing Rec | Hallucinated Rec | Wall (s) | Tok/s | Peak Mem (MB) | Mean GPU Util |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-1.5B-Instruct | 0 | 5169213 | 31.5% | 91.1% | 94.5% | +3.4% | 93.6% | 91.4% | 89.3% | 99.2% | 1174.5 | 3996 | 36039 | 97.4% |
| Qwen2.5-1.5B-Instruct | 1 | 5169223 | 31.1% | 91.5% | 93.7% | +2.2% | 86.8% | 95.7% | 88.1% | 99.8% | 640.0 | 7336 | 36071 | 91.5% |
| Qwen2.5-1.5B-Instruct | 2 | 5169259 | 31.4% | 90.3% | 92.5% | +2.2% | 92.0% | 89.6% | 66.7% | 100.0% | 1159.8 | 4045 | 36071 | 97.3% |
| Qwen2.5-7B-Instruct | 0 | 5169262 | 37.0% | 91.1% | 90.5% | -0.6% | 89.2% | 93.9% | 40.5% | 97.4% | 789.0 | 1487 | 32112 | 97.3% |
| Qwen2.5-7B-Instruct | 1 | 5169267 | 34.9% | 91.5% | 94.0% | +2.5% | 96.4% | 92.3% | 57.1% | 99.4% | 431.6 | 2723 | 32105 | 88.3% |
| Qwen2.5-7B-Instruct | 2 | 5169271 | 35.1% | 90.3% | 93.6% | +3.2% | 89.0% | 93.9% | 82.1% | 99.8% | 787.4 | 1490 | 32119 | 97.4% |
| Qwen3-0.6B | 0 | 5169183 | 32.2% | 91.1% | 94.9% | +3.8% | 92.0% | 93.9% | 91.7% | 99.4% | 573.5 | 8184 | 27476 | 89.3% |
| Qwen3-0.6B | 1 | 5169196 | 32.5% | 91.5% | 93.7% | +2.2% | 91.0% | 91.4% | 90.5% | 99.0% | 568.0 | 8265 | 27519 | 89.8% |
| Qwen3-0.6B | 2 | 5169211 | 32.2% | 90.3% | 93.9% | +3.6% | 91.2% | 93.7% | 76.2% | 100.0% | 564.5 | 8310 | 27511 | 89.5% |

### Per-Mutation-Family Breakdown (Deterministic Tier-1 vs Trained Verifiers, 3-Seed Mean on `pairs_bio_test.jsonl`, `n = 1520`)

| Verifier | `clean` | `drop_hole` | `invent_number` | `relabel_resource` | `scale_amount` | `unit_swap` | `wrong_target` | Overall (3-seed mean) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tier-1 Deterministic (`det_label`) | 90.8–94.4% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | 91.0% (`91.1 / 91.5 / 90.3%`) |
| `Qwen3-0.6B` (3-seed mean) | 91.4% | 86.1% | 99.3% | 99.6% | 89.6% | 95.7% | 95.1% | 94.2% |
| `Qwen2.5-1.5B-Instruct` (3-seed mean) | 90.8% | 81.4% | 99.5% | 99.9% | 88.0% | 95.7% | 94.7% | 93.6% |
| `Qwen2.5-7B-Instruct` (3-seed mean) | 91.5% | 59.9% | 98.2% | 99.5% | 91.4% | 95.3% | 94.1% | 92.7% |

Key observations:
- The free tier-1 deterministic layer (`~0.09 ms/pair` on CPU) already reaches `90.3%–91.5%` overall accuracy (scoring `100.0%` on 5 of 6 mutation families: `drop_hole`, `invent_number`, `relabel_resource`, `scale_amount`, `unit_swap`, and `90.8%–94.4%` on `clean`).
- The trained verifier's net gain (`+2.2%` to `+3.8%` for `Qwen3-0.6B`; `Qwen2.5-7B-Instruct` seed 0 at `90.5%` is `-0.6%` *below* the deterministic baseline) is concentrated almost entirely in `wrong_target` (`92.1%–96.0%` trained vs `0.0%` for single-step `det_label`, because an out-of-step target without full-protocol context is flagged by `verify_pair` as `hallucinated` instead of `contradicted`). On `drop_hole`, `scale_amount`, and `unit_swap`, the deterministic layer outperforms all trained models.
- **Reproducible CPU Verification (`results/align/deterministic_tier1_baseline.json`)**: Because the full Hoffman2 `pairs_bio_test.jsonl` is stored on cluster scratch rather than git, `scripts/align/eval_deterministic_baseline.py --from-s2-hard-dir data/s2_hard` reproduces the exact pipeline on the `1,982` committed real biology protocols (`1,902` used): cross-split deduplication drops `464` exact `(source, ir)` duplicates (`201` val-in-train, `255` test-in-train, `8` test-in-val; `0` remaining), and the tier-1 deterministic layer achieves `90.35% / 89.99% / 89.99%` (`n = 1378`, `0.088 ms/pair`, `100.0%` on the same 5 mutation families, `91.6%–92.6%` on `clean`, `0.0%` on `wrong_target`).

### PyTorch Profiler Trace Locations (Hoffman2 Scratch)

Large Chrome profiler traces (`torch_trace.json`) are kept on Hoffman2 scratch rather than committed to git:
- `verifier_Qwen2.5-1.5B-Instruct_s0_5169213`: `/u/scratch/y/yaniguan/protocol_align/runs/verifier_Qwen2.5-1.5B-Instruct_s0_5169213/torch_trace.json`
- `verifier_Qwen2.5-1.5B-Instruct_s1_5169223`: `/u/scratch/y/yaniguan/protocol_align/runs/verifier_Qwen2.5-1.5B-Instruct_s1_5169223/torch_trace.json`
- `verifier_Qwen2.5-1.5B-Instruct_s2_5169259`: `/u/scratch/y/yaniguan/protocol_align/runs/verifier_Qwen2.5-1.5B-Instruct_s2_5169259/torch_trace.json`
- `verifier_Qwen2.5-7B-Instruct_s0_5169262`: `/u/scratch/y/yaniguan/protocol_align/runs/verifier_Qwen2.5-7B-Instruct_s0_5169262/torch_trace.json`
- `verifier_Qwen2.5-7B-Instruct_s1_5169267`: `/u/scratch/y/yaniguan/protocol_align/runs/verifier_Qwen2.5-7B-Instruct_s1_5169267/torch_trace.json`
- `verifier_Qwen2.5-7B-Instruct_s2_5169271`: `/u/scratch/y/yaniguan/protocol_align/runs/verifier_Qwen2.5-7B-Instruct_s2_5169271/torch_trace.json`
- `verifier_Qwen3-0.6B_s0_5169183`: `/u/scratch/y/yaniguan/protocol_align/runs/verifier_Qwen3-0.6B_s0_5169183/torch_trace.json`
- `verifier_Qwen3-0.6B_s1_5169196`: `/u/scratch/y/yaniguan/protocol_align/runs/verifier_Qwen3-0.6B_s1_5169196/torch_trace.json`
- `verifier_Qwen3-0.6B_s2_5169211`: `/u/scratch/y/yaniguan/protocol_align/runs/verifier_Qwen3-0.6B_s2_5169211/torch_trace.json`

## 2. Frontier Adjudication Agreement (`results/align/frontier_agreement.json`)

> **Audit Coverage Status (`insufficient_coverage`, #101)**: The archived frontier audit dropped `189 / 300` calls (`90 / 200` on `mutation`, `99 / 100` on `parser`). Both tiers exceed the `20%` failure-rate threshold, and the `parser` tier has **no usable result** (`n = 1 < 30` minimum scored pairs; ratios set to `null`). `scripts/align/frontier_agreement.py` and `src/labpt/align/adjudicate.py` now record per-tier failure reasons (`timeout`, `missing_binary`, `missing_command`, `nonzero_exit`, `unparsed_output`), emit `null` for any ratio with `n < --min-scored` (default `30`), and fail non-zero when any tier exceeds `--max-failure-rate` (default `0.20`).

| Tier | Attempted | Scored (`n`) | Failed | Coverage | Status | Frontier vs Construction (95% CI) | Det vs Construction | Det vs Frontier (95% CI) | Det vs Frontier Binary (95% CI) |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | --- | --- |
| `mutation` | 200 | 110 | 90 | 55.0% | `insufficient_coverage` | `62.7%` (`53.4%–71.2%`) | `84.5%` | `64.5%` (`55.3%–72.9%`) | `74.5%` (`65.7%–81.8%`) |
| `parser` | 100 | 1 | 99 | 1.0% | `insufficient_coverage` (not available) | n/a | n/a | `null` (`n < 30`) | `null` (`n < 30`) |

- **Parser tier (independent rule-parser IR on real protocol text)**: **Not available** — `99 / 100` adjudication calls failed, leaving `n = 1` scored pair (previously written as `det_vs_frontier: 0.0`, now `null`). Until re-run with retries and `>= 80%` valid-call coverage (`n >= 30`), no parser-tier agreement claim is supported.
- **Label-ceiling implication for Section 1**: Even on the `110` completed `mutation` calls (subject to `45%` non-response bias), the external frontier adjudicator agrees with the synthetic construction labels on only **`62.7%`** of pairs (95% Wilson CI `53.4%–71.2%`). Consequently, the `90.5%–94.9%` small-verifier accuracies in Section 1 measure agreement with the deterministic mutation-construction labels, **not** `90%+` agreement with independent external adjudication.
- Latency across `297` completed/timed calls: mean `2.79 s`, median `2.39 s`.
