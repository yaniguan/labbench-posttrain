# Protocol IR-to-Source Alignment Results

This document records the measured results of the 3-tier protocol IR-to-source alignment cascade:

1. Deterministic span-grounding, unit-conversion, and hole-coverage layer (`src/labpt/align/`).
2. Fine-tuned small-model span-to-IR verifier (9 LoRA SFT runs across 3 Qwen model sizes x 3 seeds on Hoffman2).
3. External frontier-model adjudication audit on held-out pairs (`results/align/frontier_agreement.json`).

## 1. Small-Model Verifier SFT Sweep (9 Runs, Hoffman2)

All 9 jobs (`5169183`–`5169271`) completed on Hoffman2 (`pi_sautet` / `pi_shared`). Raw `eval.json` and `profile.json` files are stored under `results/align/verifiers/<run>/`.

| Model | Seed | Slurm Job | Base Acc | Trained Acc | Entailed Rec | Contradicted Rec | Missing Rec | Hallucinated Rec | Wall (s) | Tok/s | Peak Mem (MB) | Mean GPU Util |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-1.5B-Instruct | 0 | 5169213 | 31.5% | 94.5% | 93.6% | 91.4% | 89.3% | 99.2% | 1174.5 | 3996 | 36039 | 97.4% |
| Qwen2.5-1.5B-Instruct | 1 | 5169223 | 31.1% | 93.7% | 86.8% | 95.7% | 88.1% | 99.8% | 640.0 | 7336 | 36071 | 91.5% |
| Qwen2.5-1.5B-Instruct | 2 | 5169259 | 31.4% | 92.5% | 92.0% | 89.6% | 66.7% | 100.0% | 1159.8 | 4045 | 36071 | 97.3% |
| Qwen2.5-7B-Instruct | 0 | 5169262 | 37.0% | 90.5% | 89.2% | 93.9% | 40.5% | 97.4% | 789.0 | 1487 | 32112 | 97.3% |
| Qwen2.5-7B-Instruct | 1 | 5169267 | 34.9% | 94.0% | 96.4% | 92.3% | 57.1% | 99.4% | 431.6 | 2723 | 32105 | 88.3% |
| Qwen2.5-7B-Instruct | 2 | 5169271 | 35.1% | 93.6% | 89.0% | 93.9% | 82.1% | 99.8% | 787.4 | 1490 | 32119 | 97.4% |
| Qwen3-0.6B | 0 | 5169183 | 32.2% | 94.9% | 92.0% | 93.9% | 91.7% | 99.4% | 573.5 | 8184 | 27476 | 89.3% |
| Qwen3-0.6B | 1 | 5169196 | 32.5% | 93.7% | 91.0% | 91.4% | 90.5% | 99.0% | 568.0 | 8265 | 27519 | 89.8% |
| Qwen3-0.6B | 2 | 5169211 | 32.2% | 93.9% | 91.2% | 93.7% | 76.2% | 100.0% | 564.5 | 8310 | 27511 | 89.5% |

Key observations:
- `Qwen3-0.6B` is the most consistent across seeds (`94.9% / 93.7% / 93.9%`, mean `94.2%`), with high `missing` recall (`91.7% / 90.5% / 76.2%`), lowest peak memory (`~27.5 GB`), and highest throughput (`~8.2k tok/s`).
- `Qwen2.5-1.5B-Instruct` achieves `94.5% / 93.7% / 92.5%` (mean `93.6%`).
- `Qwen2.5-7B-Instruct` achieves `90.5% / 94.0% / 93.6%` (mean `92.7%`), with `missing` recall dropping to `40.5%` on seed 0.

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

- Held-out mutation sample (`n = 110` scored, `90` failed/timed out):
  - Deterministic layer vs construction label: `84.5%`
  - Frontier adjudicator vs construction label: `62.7%`
  - Deterministic vs frontier exact 4-way agreement: `64.5%`
  - Deterministic vs frontier binary (entailed vs non-entailed) agreement: `74.5%`
- Latency across `297` calls: mean `2.79 s`, median `2.39 s`.
