# Wave 8 (`L3`): Multimodal `[molecules]+[physics]` 4D Protocol-Packed `SFT -> DPO -> GDPO`

## 1. Motivation & Bottleneck Addressed

In Wave 6 (`M2`), zero-shot injection of structured upstream chemical perception (`[molecules]`: OCSR SMILES, formula, molecular weight, molar stoichiometry, functional-group reactivity) and physical perception (`[physics]`: WignerFlow thermal stability window, pH safety envelope, mixing shear/viscosity, hazard constraints) **degraded** zero-shot `LAB-Bench ProtocolQA` accuracy (`-10.9 pp` on `Qwen3-8B`, `-3.1 pp` on `Qwen3-1.7B`). Two mechanisms caused this zero-shot regression:

1. **Unconditioned Bracket-Tag & Modality Shift**: Pre-trained text policies had never been supervised on structured `[molecules] ... [/molecules]` and `[physics] ... [/physics]` envelopes, causing bracket-tag interference with `[ANSWER] ... [/ANSWER]` / `[ANSWER_START] ... [ANSWER_END]` parsers and over-attention to auxiliary descriptor tokens.
2. **Lack of Distractor Immunity**: When upstream multi-panel OCSR or WignerFlow perception emits noisy or irrelevant context from adjacent reaction schemes, uncalibrated policies hallucinate distractor reagents or temperatures into downstream protocol decisions.

Meanwhile, Wave 7 (`posttrain/protocol_packing.py`) established that whole-protocol Best-Fit Decreasing (`OBFD`) packing with per-protocol `position_ids` reset, 4D block-diagonal causal attention masks (`0.0` cross-protocol attention leakage), and equal-per-protocol loss normalization (`protocol_pack_seq_norm`) delivers `2.85x` GPU `tok/s` and `#1` Iso-Wall-Clock `BioProBench` accuracy (`+4.91 pp` over `naive_global_pad`).

Wave 8 unifies **multimodal physical grounding**, **distractor immunity**, and **4D protocol-packed `SFT -> DPO -> GDPO` alignment** in two additive, zero-conflict modules:
- `posttrain/multimodal_context.py`
- `scripts/posttrain/run_multimodal_packed_gpu.py`

---

## 2. Architecture & Mathematical Formulation

### 2.1 Zero-Leakage `[molecules]` + `[physics]` Synthesis (`synthesize_multimodal_context`)

Given any wet-lab prompt $x$ (`BioProBench` `PQA`/`ORD`/`ERR`/`GEN`, `Operator` trajectories, or `LAB-Bench` `ProtocolQA`), `extract_observable_protocol_text(x)` strips all multiple-choice options (`Choices:`, `Options:`) and output formatting footers before chemical/physical extraction, guaranteeing **strict zero answer-label or option leakage**.

From the observable protocol stem $x_{\text{obs}}$, `synthesize_multimodal_context` deterministically resolves named entities against `WETLAB_REAGENT_DB` and quantitative regex/unit parsers to construct:

```text
[molecules]
reagents: Tricine (SMILES=O=C(O)CNC(CO)(CO)CO, C6H13NO5, MW=179.17 g/mol, pKa=8.15, zwitterionic_buffer); ...
stoichiometry: 0.895 g Tricine -> 5.00 mmol, ~99.9 mM in 50.00 mL; ...
volume_balance: n_transfers=3; sum_vol=160.00 mL; max_step_vol=100.00 mL; pipette_bounds=ok
reactivity: strong_base_titrant; zwitterionic_non_chelating
[/molecules]
[physics]
thermal_window: [0.0, 37.0] C (observed_C=[22.0]; step_temps_in_bounds=True)
ph_bounds: [6.8, 8.8] (observed_pH=[7.0])
mixing_envelope: low_shear_gentle_inversion_or_pipet (avoid_high_speed_vortex=True, eta_rel=1.08)
hazard_constraints: corrosive_base; standard_bsl1_ppe_well_capacity_ok
[/physics]
```

### 2.2 Context-Dropout & Distractor-Immunity Curriculum (`apply_multimodal_curriculum`)

To prevent over-reliance on upstream perception while preserving plain-text performance, every training split (`SFT`, `DPO`, `GDPO`) is mapped through a seeded stratified curriculum:

$$
p(\text{condition}) =
\begin{cases}
0.50 & \text{Matched Grounded } [{\tt molecules}] + [{\tt physics}], \\
0.25 & \text{Noisy / Unrelated Upstream Distractor } [{\tt molecules}] + [{\tt physics}], \\
0.25 & \text{Plain Protocol Text (Context Dropout, zero tags)}.
\end{cases}
$$

Under `distractor` (`25%`), `synthesize_distractor_context` attaches chemically valid but domain-disjoint OCSR/WignerFlow blocks while keeping the gold target $y^\star$ fixed to the true protocol, training cross-attention heads to verify alignment between `[molecules]`/`[physics]` and the protocol text before conditioning on them.

### 2.3 Multimodal-Block-Preserving 4D `protocol_pack_seq_norm`

Long wet-lab protocols (`ORD` up to `28,155` chars; `LAB-Bench ProtocolQA` up to `14,391` chars) can exceed single-item token caps. `encode_multimodal_protocol_example` and `truncate_multimodal_prompt_ids` preserve the complete `[molecules]...[/molecules]\n[physics]...[/physics]` prefix alongside complete trailing step lines and `[ANSWER_START]` / `[ANSWER]` tags, feeding whole protocol segments into Wave 7's 4D block-diagonal `protocol_pack_seq_norm` objective:

$$
\mathcal{L}_{\text{MM-SFT}}(\theta)
= \frac{1}{M} \sum_{m=1}^{M} \frac{1}{|C_m|} \sum_{t \in C_m}
-\log \pi_\theta\!\left(y_{m,t} \;\middle|\; y_{m,<t},\, c_m,\, x_m;\, \mathbf{M}_{\text{4D}}\right),
$$

where $\mathbf{M}_{\text{4D}}[b, 1, q, k] = 0$ iff $\text{proto}(b, q) = \text{proto}(b, k) \ge 0 \land k \le q$ (`0.0` cross-protocol attention leakage across mixed `matched`, `distractor`, and `plain` protocols packed in the same `2048`-token bin).

### 2.4 Multimodal Consistency Verifier Reward (`r_mm_phys`) for DPO & GDPO

`score_multimodal_consistency` computes a deterministic physical consistency score $r_{\text{mm\_phys}}(x, \hat{y}) \in [0, 1]$ from four verifiable sub-checks against the true protocol envelope:

$$
r_{\text{mm\_phys}}(x, \hat{y})
= 0.35\, r_{\text{thermal}} + 0.20\, r_{\text{pH\_shear}} + 0.35\, r_{\text{stoich\_vol}} + 0.10\, r_{\text{reagent}},
$$

checking:
- **Thermal Stability (`r_thermal`)**: Smooth exponential penalty on excursions outside $[T_{\min}, T_{\max}]$ (including enzyme denaturation, urea carbamylation $> 37\,^\circ\text{C}$, and SDS cold precipitation $< 15\,^\circ\text{C}$).
- **pH & Shear Compliance (`r_pH_shear`)**: Buffer $\text{p}K_a$/pH bounds, fragile cell/nuclear RCF caps, and high-shear vortexing bans when `avoid_high_speed_vortex=True`.
- **Stoichiometry & Volume Conservation (`r_stoich_vol`)**: Pipette range checks (`P2`–`P1000`), microplate/microtube overfill limits, quantitative retention, and $1000\times$ unit-error rejection.
- **Reagent Grounding & Anti-Distractor Gate (`r_reagent`)**: Rewards conserving grounded reagents and assigns `0.0` if distractor-only reagents leak into the generated protocol.

In **Arm 4 (`mm_packed_sft_dpo_gdpo`)**:
1. **Stage 1 (`MM-Packed SFT`)**: Trains LoRA (`r=16, alpha=32`) with 4D `protocol_pack_seq_norm` under the `50/25/25` curriculum.
2. **Stage 2 (`4D-Packed Multimodal DPO`)**: Optimizes length-normalized 4D-packed DPO (`protocol_pack_seq_norm`, $\beta = 0.35$) against counterfactual physical-violation and distractor-hallucination negatives verified by $r_{\text{mm\_phys}}(y^+) > r_{\text{mm\_phys}}(y^-)$.
3. **Stage 3 (`Multimodal Verifier GDPO`)**: Runs online multi-reward GDPO (`advantage_mode="gdpo"`, `k3` Reverse-KL anchored to the frozen `MM-Packed SFT` policy) normalizing three decoupled channels (`reward/task_correctness: 1.0`, `reward/mm_phys: 0.8`, `reward/format_and_calib: 0.5`) within each rollout group prior to aggregation.

---

## 3. Round 05 (`R05`) Memory Squeeze & Stale-Lock Resilience

### 3.1 Fused Chunked Selective Log-Softmax (`chunked_selective_logprobs`)

On 151,936-token vocabularies (`Qwen/Qwen3-1.7B`, `Qwen/Qwen3-4B`, `Qwen/Qwen3-8B`), materializing dense `[B, T, V]` `float32` logits + `log_softmax` allocates `2.4-4.8 GB` of transient logit + backward buffers per packed step (`2 * 1536 * 151,936 * 4 = 1.87 GB` forward FP32 logits plus `log_softmax` and gradient tensors).

`posttrain/multimodal_context.py` eliminates full-vocabulary logit materialization across **all three training stages (`4D-Packed SFT`, `4D-Packed DPO`, and `Multimodal Verifier GDPO`)**:

1. **Backbone-Only Forward (`forward_hidden_states_batch`)**: Runs the transformer decoder (`Qwen3Model` / `GPT2Model`, unwrapped cleanly across PEFT `LoraModel`) with `use_cache=False` to obtain post-norm hidden states $\mathbf{H} \in \mathbb{R}^{B \times T \times D}$ without calling `lm_head` on prompt or padding tokens.
2. **Custom-Autograd `256`-Token Selective Slices (`chunked_selective_logprobs`)**: Gathers only supervised shifted completion positions (`active_mask`, or all shifted positions when `active_mask=None`) and evaluates exact `target_logit - logsumexp(logits_chunk)` in chunks of `chunk_tokens = 256`:
   $$
   \ell_i = \mathbf{h}_i^\top \mathbf{w}_{y_i} + b_{y_i} - \log \sum_{v=1}^{V} \exp\!\left(\mathbf{h}_i^\top \mathbf{w}_v + b_v\right),
   \qquad
   \frac{\partial \mathcal{L}}{\partial \mathbf{z}_i} = g_i \left(\mathbf{e}_{y_i} - \operatorname{softmax}(\mathbf{z}_i)\right),
   $$
   bounding the peak vocabulary buffer in **both forward and backward** to `[256, 151,936]` (`155.58 MB` in `float32` — a **`> 80%` peak logit-step memory reduction** with `< 1e-5` forward and backward gradient parity).
3. **LoRA Non-Reentrant Activation Checkpointing (`enable_lora_gradient_checkpointing`)**: Enables `gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})` + `enable_input_require_grads()` on multi-billion-parameter LoRA runs (`--gradient-checkpointing`, enabled by default).

### 3.2 Self-Healing Liveness-Checked Seed Locks (`run_multimodal_packed_gpu.py`)

Each per-seed lock (`seed_<k>.lock/owner.json`) records structured owner metadata:

```json
{"pid": 12345, "host": "n1058", "slurm_job_id": "3493050", "timestamp": 1732915200.0}
```

When an existing `seed_lock` is encountered after an `OOM` (`SIGKILL`) or node preemption, `_try_acquire_lock` queries `squeue -h -j <slurm_job_id> -o "%T"` (when `squeue` is available), probes same-host `os.kill(pid, 0)` liveness, and falls back to TTL age expiry. Dead-owner locks emit a `RuntimeWarning`, are atomically renamed (`os.replace`) and cleaned up without TOCTOU races, and allow retry workers to proceed immediately while strictly respecting active concurrent jobs.

---

## 4. Controlled Experimental Matrix & Contamination Guards

All 4 controlled arms are evaluated across **3 context conditions** (`plain`, `matched`, `distractor`) on held-out `BioProBench` `test` (`PQA`, `ORD`, `ERR`, `GEN`) and held-out `LAB-Bench` (`ProtocolQA` `n=108` + `CloningScenarios` `n=33`):

1. `base_zero_shot`: Frozen `Qwen/Qwen3-1.7B` (plus optional `Qwen/Qwen3-4B`/`8B` comparison).
2. `text_only_packed_sft`: 4D `protocol_pack_seq_norm` SFT on plain text (`3` seeds: `0, 1, 2`).
3. `mm_packed_sft`: 4D `protocol_pack_seq_norm` SFT with the `50/25/25` Multimodal Curriculum (`3` seeds: `0, 1, 2`).
4. `mm_packed_sft_dpo_gdpo`: Full 3-stage `MM-Packed SFT -> 4D-Packed DPO -> Multimodal Verifier GDPO` (`3` seeds: `0, 1, 2`).

**Zero-Contamination Guarantees**:
- `SplitGuard` enforces `0` train/val/test group overlap across `BioProBench` and post-cutoff canary scanning.
- `LabBenchEvalOnlyGuard` indexes all `data/labbench/*-public.jsonl` UUIDs and normalized protocol/question SHA-256 stems, blocking any `eval_only=True` or `LAB-Bench` record from entering `SFT`, `DPO`, or `GDPO`.

---

## 5. Reproducing Locally & on UCLA Hoffman2

```bash
# 1. Run offline unit & differential equivalence tests
pytest tests/test_multimodal_packed.py tests/test_protocol_packing.py -q

# 2. Fast end-to-end smoke verification (uses cached Qwen3-1.7B if present in HF_HOME, else tiny LM)
python scripts/posttrain/run_multimodal_packed_gpu.py --smoke

# 3. Full 3-seed x 4-arm BF16 + LoRA GPU study on Qwen/Qwen3-1.7B
python scripts/posttrain/run_multimodal_packed_gpu.py \
  --model-name Qwen/Qwen3-1.7B \
  --compare-zeroshot-models Qwen/Qwen3-4B \
  --seeds 0 1 2 \
  --out-dir results/multimodal_packed \
  --checkpoint-root /u/scratch/y/yaniguan/autolab_gpu/wave8/checkpoints/posttrain
```
