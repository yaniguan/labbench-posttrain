# Protocol Density, Interleaved Trajectories and `cu_seqlens` Packing

This pipeline turns single-protocol text into training data that reflects how a robot actually
runs protocols: one arm, many instruments, several protocols in flight at once, and strict
time windows on a few critical steps.

```
protocols.jsonl
  -> posttrain.protocol_density      per-1k-token density, cleaning, implicit-action enrichment
  -> posttrain.protocol_interleave   per-protocol op graph -> multi-protocol DAG schedule
                                     with time padding (protocol-trajectory/v1)
  -> posttrain.varlen_packing        best-fit-decreasing packing with cu_seqlens, per-document
                                     position_ids and block-diagonal causal masks
  -> transformer
```

## 1. Density analysis and cleaning (`posttrain/protocol_density.py`)

`analyze_protocol(text)` returns per-1k-token rates of:

- **actions**: hands-on verbs (pipette, add, transfer, mix, wash, aspirate ...) and
  instrument/wait verbs (incubate, centrifuge, heat, dry ...). Ambiguous noun/verb forms such as
  "plate" count only in imperative position.
- **quantities**: volume, mass, concentration, temperature, duration, speed (rpm / x g), pH,
  ratios and `key=value` parameters. Yield percentages are not counted.
- **state-transition conditions**: "until", "when", "once", "after ... min", "if", colour or
  phase-change criteria.
- **waits** and **filler** (safety notes, boilerplate, hedging).

It also reports `filler_token_ratio`, a combined `density_score`, and flags
(`low_action_density`, `low_quantity_density`, `filler_heavy`, `wait_dominated_text`).

`clean_protocol` removes filler segments and verifies that every quantity survives.
`enrich_implicit_actions` adds clause-level `[implicit]` primitives, such as tip changes,
transport into and out of instruments, lid handling and mixing after additions. It also flags
missing parameters: volume, mix, wash count, incubation temperature and time, and centrifuge
speed and time.

`estimate_duty_cycle` estimates hands-on time (default 20 s per hands-on verb) against parsed
waits. `classify_time_padding` assigns each protocol to one of the classes below:

| class | examples | handling |
|---|---|---|
| `tight_window` | TMB/substrate development + stop, trypsinization, heat shock, fixation, quench, lysis, digestion, centrifuge -> immediate transfer, "exactly N min" | the hold and the next hands-on step are coupled with zero slack; the arm is reserved `tight_pad_seconds` before the hold ends |
| `ramp` | centrifuge spin-up/down, heating to temperature, furnace/calcination, thermocycler | instrument ramp seconds are added |
| `flexible_hold` | overnight, 4 °C hold, pause points, coat/block, equilibration | can stretch up to `flex_max_wait_s`; becomes a buffer for other protocols |

## 2. Interleaved trajectories (`posttrain/protocol_interleave.py`)

`build_protocol_graph` lowers each protocol into `active` (arm), `load`, `hold` (instrument)
and `unload` ops. It detects instruments, expands repeated washes, applies
`DEFAULT_PADDING_SECONDS`, and keeps the textual order. `schedule_interleaved` runs
resource-constrained list scheduling over several graphs. It enforces instrument capacities,
deck-slot admission (`deck_slots`), cross-protocol `depends_on` edges, and the padding rules
above. `check_trajectory` independently re-verifies:

- precedence;
- capacity;
- tight-window slack;
- deck occupancy.

`compare_serial_vs_interleaved` reports makespan speed-up and arm utilization.
`Trajectory.to_dict()` emits the shared `protocol-trajectory/v1` schema, which `labshift`
also exports.

## 3. Variable-length packing (`posttrain/varlen_packing.py`)

This module complements `posttrain/protocol_packing.py`, which packs prompt/completion pairs for SFT
and DPO. `varlen_packing` handles whole-document language modelling of protocol and trajectory
text. It adds the flat varlen `cu_seqlens` interface, a FlexAttention mask, and a gradient-level
leakage probe.

`pack_documents` packs token sequences into rows with best-fit decreasing. Each row carries:

- `cu_seqlens`, `max_seqlen`;
- `position_ids` that reset to 0 at every document boundary;
- `doc_ids`;
- `labels`, set to -100 on each document's first token so nothing is predicted across a
  boundary.

`flat_cu_seqlens` / `collate_varlen` build the global `cu_seqlens` (padding becomes its own
segment) for `flash_attn_varlen_func`. `block_causal_mask_from_doc_ids` builds a 4D
block-diagonal causal mask for SDPA/eager attention. `flex_document_mask_mod` builds the
FlexAttention equivalent. `attention_leakage_probe` perturbs one document and measures the
change in the logits and gradients of the others.

Tests (`tests/test_varlen_packing.py`) run a tiny Qwen2 model and assert:

- packed logits equal standalone logits (atol 1e-5);
- perturbing document A changes neither the logits nor the gradients of document B (zero
  leakage);
- naive concatenation without the mask leaks (negative control).

## Usage

```bash
python scripts/posttrain/build_interleaved_protocol_dataset.py \
  --protocols data/protocols.jsonl --out-dir runs/protocol_corpus \
  --tokenizer Qwen/Qwen2.5-0.5B --max-seq-len 4096 --group-size 3 --deck-slots 6 \
  --grouping duration_balanced
```

Outputs:

- `protocols.jsonl`: cleaned and enriched text plus density reports;
- `trajectories.jsonl`;
- `packed.jsonl`: `input_ids`, `labels`, `position_ids`, `cu_seqlens`, `doc_ids`;
- `report.json`.

## Reference numbers (8,316-protocol auto-lab corpus)

Token counts depend on the tokenizer. Totals relative to cl100k:

| tokenizer | o200k | GPT-2 | Llama-3 | Qwen2.5 | Mistral | SciBERT |
|---|---|---|---|---|---|---|
| relative total | 0.985 | 1.017 | 1.000 | 1.062 | 1.204 | 0.924 |

The median protocol is 173 cl100k tokens (p95 534, max 4,626). Digit-splitting tokenizers
inflate quantities: `12,000 ×g` is 5 tokens in cl100k, 8 in Qwen2.5 and 9 in Mistral.
Quantity spans take 6.9% / 8.8% / 10.5% of tokens in wet-lab protocols under these three
tokenizers.

Wet-lab protocols, per 1k cl100k tokens:

- 40.0 actions;
- 26.2 quantities;
- 7.5 state transitions;
- 7.9 waits;
- 22% of tokens in filler.

The median robot duty cycle is 3.7% (20 s per hands-on action), and 64.8% of protocols have
the arm busy less than 10% of the time.

Full-corpus build with the Qwen2.5 tokenizer and 4,096 tokens per row:

- 6,511 / 8,316 protocols kept, 2,170 three-protocol trajectories;
- interleaving speed-up over serial: median 1.53x, p90 2.90x (`duration_balanced` grouping),
  versus median 1.30x for `random`;
- packing efficiency 99.85%, 5.7 documents per row.

## 4. Hoffman2 GPU Benchmark: `cu_seqlens` SFT -> `GDPO` RLVR (`Qwen/Qwen3-1.7B`, #70)

Executed via `scripts/posttrain/run_interleaved_varlen_operator_gpu.py` + `posttrain/trajectory_rlvr.py` (#69) on UCLA Hoffman2 (`g34` RTX PRO 6000 Blackwell & `g33`, `SplitGuard=76d3b5342d5b2436`, archived in `results/posttrain/interleaved_varlen_operator/`):

- **Packing & Throughput**: `varlen_cuseqlens_traj_sft` lifts packing efficiency from `46.96%` (`naive_padded_traj_sft`, `53.04%` pad waste) to **`99.15%`** (`0.85%` pad waste), doubling active throughput from `5,419.7 tok/s` to **`11,069.9 tok/s` (`2.04x`)** with exact `0.000000` cross-document logit and gradient leakage (`attention_leakage_probe`).
- **Held-Out `protocol-trajectory/v1` Scheduling (`n = 36`)**:
  - Trajectory parse rate climbs `0.0000` (Base) -> `0.1667` (`naive_padded_traj_sft`) -> `0.2083` (`varlen_cuseqlens_traj_sft`) -> **`0.9305`** (`varlen_cuseqlens_sft_gdpo`), while `op_coverage` rises `0.1253 -> 0.2243` (`+79.0%`) and trajectory reward reaches **`0.0848 +/- 0.0034`** (vs `0.0650 +/- 0.0561` for naive padded SFT).
- **Heterogeneous Short/Long BFD Finding (#68)**: Global `_bfd` concentrates short `protocol2actions` JSON targets (`40-60` tokens) into tail rows behind 80+ long `<trajectory>` rows (`500-800` tokens), causing seed-sensitive recency drift under token-averaged cross-entropy; `window_size` + `per_document_nll` in `posttrain/varlen_packing.py` (#72) resolves this task segregation.
