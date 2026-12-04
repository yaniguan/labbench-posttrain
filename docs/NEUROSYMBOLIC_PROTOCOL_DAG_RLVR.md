# Neuro-Symbolic Non-Standard Protocol -> `ProtocolDAG` RLVR Environment & 4D DAG Sequence Packing

`posttrain/protocol_dag_rlvr.py` compiles messy, colloquial wet-lab and chemistry bench notes into formally verified `autolab-protocol-dag/v1` execution graphs, packs variable-length DAG trajectories under `protocol_pack_seq_norm` with `0.0` cross-DAG attention leakage, and scores GRPO/GDPO rollouts with a 4-channel anti-reward-hacking verifiable reward (`RewardPacket`).

```text
Non-standard bench notes ("RT", "on ice", "after / prior to", "meanwhile", "3x wash", vague traps)
  -> NonStandardProtocolDAGCompiler (Live API / Local HF CausalLM / Deterministic Discourse + CEGAR)
  -> DeterministicRuleEngine        (UnitShorthand, AbstainOnVagueQuantity, TipAndCapHygiene, BernsteinSSA)
  -> FormalProtocolDAGVerifier      (Rank tau(u)<tau(v), Bernstein/Confluence, Picard nL Cuts, Bellman-Ford STN)
  -> compute_dag_rlvr_reward        (r_schema, r_rules, hard-gate r_formal, anti-serialization r_dag_f1)
  -> pack_protocol_dag_sequences    (OBFD + cu_seqlens + 4D block-diagonal causal mask + seq_norm NLL)
```

---

## 1. Canonical `autolab-protocol-dag/v1` Schema & Topological 4D `protocol_pack_seq_norm`

### Canonical Graph Representation

Each `ProtocolDAG` (`schema = "autolab-protocol-dag/v1"`) captures branching, concurrent shared-stock draws, synchronization merges, and explicit epistemic abstention:

- **`vessels: dict[str, ResourceWellSpec]`**:
  - `resource_id`: vessel, reagent stock, instrument, or waste sink identifier.
  - `initial_volume_nl`, `capacity_nl`: strict Python `int` nanoliters (`1 μL = 1,000 nL`, `1 mL = 1,000,000 nL`), eliminating floating-point drift in mass-balance proofs.
  - `initial_capped`: `bool` tracking whether sealable tubes start capped.
  - `kind`: `"vessel" | "reagent_stock" | "instrument" | "waste"`.
- **`nodes: list[DAGNode]`**:
  - `node_id`, `op`, `text`, `duration_s`, `temp_c`, `tip_policy`.
  - `reads_resources`, `writes_resources`: explicit SSA/Bernstein resource footprints.
  - `volume_deltas_nl: dict[str, int]`: signed integer nanoliter volume changes per resource.
  - `topological_rank: int`: explicit acyclicity rank certificate $\tau(u) \in \mathbb{Z}_{\ge 0}$.
- **`edges: list[DAGEdge]`**:
  - `src`, `dst`, `min_lag_s`, `max_lag_s` (`None` for $+\infty$), and `hazard` (`"CAUSAL" | "RAW" | "WAR" | "WAW" | "SYNC"`).
- **Serialization (`serialize_protocol_dag`, `parse_protocol_dag`)**:
  - Sorts nodes by `(topological_rank, node_id)` and edges by `(tau(src), src, tau(dst), dst)` so every causal parent precedes its children in the autoregressive token stream.
  - Supports both compact canonical JSON (`fmt="json"`) and compact line-oriented topological DSL (`fmt="dsl"`, header `DAG/v1`), as well as `<think>...</think>` reasoning prefixes and `[ANSWER_START]...[ANSWER_END]` wrappers.

### 4D Block-Diagonal Sequence Packing (`pack_protocol_dag_sequences`)

Variable-length `(prompt, ProtocolDAG)` pairs are packed into fixed-capacity bins via deterministic Best-Fit Decreasing (`obfd_pack_sequences`):

1. **`cu_seqlens` & `cu_seqlens_flat`**: `int32` cumulative sequence boundaries compatible with FlashAttention varlen kernels.
2. **Per-DAG `position_ids` reset**: `0 .. L_m - 1` for each packed DAG $m$, matching standalone single-sequence RoPE/learned positional phases.
3. **4D Additive Block-Diagonal Causal Mask `(B, 1, S, S)`**: token $q$ attends to $k$ iff `protocol_ids[b, q] == protocol_ids[b, k] >= 0` and $k \le q$ (padding queries attend only to their own diagonal $k = q$ to prevent `softmax` `NaN`s).
4. **Boundary-safe `labels`**: prompt tokens, padding, and the first token of every packed DAG carry `IGNORE_INDEX = -100`.
5. **Equal-per-DAG `protocol_pack_seq_norm` loss (`protocol_dag_seq_norm_loss`)**:
   $$\mathcal{L}_{\text{seq\_norm}} = \frac{1}{M}\sum_{m=1}^{M} \frac{1}{|C_m|} \sum_{t \in C_m} \ell_{m, t}$$
   preventing large multi-branch synthesis graphs from drowning out compact abstention or assay graphs.

`probe_dag_pack_attention_leakage` verifies exact `0.0` post-softmax cross-DAG attention leakage, `0.0` forward logit perturbation delta on sibling DAGs, and `0.0` backward gradient leakage into perturbed sibling embeddings.

---

## 2. Non-Standard Protocol Perturbation & `NonStandardProtocolDAGCompiler`

### Realistic Wet-Lab / Chemistry Perturbations (`perturb_protocol_dag`)

From clean ground-truth `ProtocolDAG`s, the perturber synthesizes messy natural-language bench notes annotated with `perturbation_tags`:

| Perturbation Class | Example Surface Realization | Required Compiler Behavior |
|---|---|---|
| `colloquial_shorthand` | `"at RT"`, `"on ice"`, `"overnight"`, `"quick spin"`, `"50 μL"` | Canonicalize to `22.0 °C`, `4.0 °C`, `57600 s`, `30 s`, `50000 nL` |
| `retroactive_inversion` | `"Add 150 μL quench_buf to rxn_vial (within 30 s) after you stir rxn_vial at RT for 10 min."` / `"...; prior to this, ..."` | Invert anti-causal discourse order into true causal edge `stir -> add_quench` |
| `parallel_discourse` | `"Meanwhile, in a separate tube (tube_B), ..."` + `"Once both tubes are ready, transfer ..."` | Keep `tube_A` and `tube_B` on concurrent rank-0 branches and merge at `transfer` |
| `wash_loop_macro` | `"3x wash spin_tube with 200 μL pbst_stock."` | Unroll into 3 sequential `wash` nodes with exact `-200,000 nL` stock draws |
| `vague_quantity_trap` | `"First add a splash of lysis_buffer to tube_A..."`, `"a pinch of..."`, `"until it looks right"` | Set `abstained=True` with `abstain_reasons`; **never** fabricate nanoliter volumes |

### Pluggable Backends & CEGAR Self-Repair

`NonStandardProtocolDAGCompiler` accepts any `ProtocolLLMBackend`:

- **`LiveAPIDAGBackend`**: structured JSON-schema generation against OpenAI-compatible (`/v1/chat/completions`), Google Gemini (`generateContent`), and Anthropic (`/v1/messages` tool schema) endpoints with injectable `transport_fn`.
- **`TransformersCausalLMDAGBackend`**: local HuggingFace `PreTrainedModel` generation (`model.generate`) with counterexample prompt conditioning.
- **`DeterministicDiscourseDAGBackend`**: offline discourse & grammar parser handling retroactive inversions, parallel branch resets, loop unrolling, unit normalization, and vague-quantity abstention.
- **CEGAR Loop (`compile(..., max_cegar_iters=4)`)**: iteratively evaluates each candidate with `DeterministicRuleEngine` and `FormalProtocolDAGVerifier`, formatting exact `FormalViolationWitness` counterexamples back to the backend and applying sound symbolic repairs (rank certificate recomputation, shorthand canonicalization, missing Bernstein `RAW`/`WAR`/`WAW` hazard edges, and missing `close_cap` before agitation).

---

## 3. Deterministic Rule Engine & `FormalProtocolDAGVerifier`

### Deterministic Rules (`DeterministicRuleEngine`)

1. **`UnitShorthandRule`**: verifies strict integer nanoliter `volume_deltas_nl`, positive durations, and canonicalized temperature/duration fields (`RT` $\to 22\,^\circ\text{C}$, `on ice` $\to 4\,^\circ\text{C}$, `overnight` $\ge 36{,}000\text{ s}$).
2. **`AbstainOnVagueQuantityRule`**: enforces two-sided epistemic honesty — candidates **must** abstain without fabricated volume deltas when vague spans are present, and **must not** lazily abstain on well-specified protocols.
3. **`TipAndCapHygieneRule`**: rejects liquid access on sealed vessels prior to `open_cap`, rejects high-energy agitation (`vortex`, `centrifuge`, `shake`, `invert`) on uncapped vessels without `close_cap`, and flags cross-vessel pipette tip reuse lacking `tip_policy="fresh_tip"`.
4. **`BernsteinSSAHazardRule`**: verifies consistency between `volume_deltas_nl` and declared `reads_resources` / `writes_resources`, and checks SSA data-hazard coverage across concurrent branches.

### Formal Mathematical Verification (`FormalProtocolDAGVerifier`)

1. **Acyclicity & Topological Rank Certificate**: verifies unique node IDs, valid endpoints, cycle absence (with DFS cycle witness extraction), and strict integer rank monotonicity $\forall (u, v) \in E,\; \tau(u) < \tau(v)$.
2. **Bernstein Hazard Completeness & Confluence**: checks $W(u)\cap R(v) = R(u)\cap W(v) = W(u)\cap W(v) = \emptyset$ across all incomparable pairs $\{u, v\}$ on stateful resources (allowing commutative draws on `reagent_stock` and dumps into `waste`), and simulates extremal topological extensions ($\pi_{\text{lex}}$ vs $\pi_{\text{rev}}$) to certify terminal-state confluence.
3. **Integer-Nanoliter Poset Cut Volume Safety (Picard Min-Cut)**: solves exact integer Dinic max-flow over $(V, E)$ for both $+\Delta V_{u, r}$ and $-\Delta V_{u, r}$ on every resource $r$, certifying
   $$0 \le V_{r, 0} + \sum_{u \in I} \Delta V_{u, r} \le \text{capacity\_nl}_r \quad \forall \text{ poset order ideals } I \subseteq V$$
   across all $2^{|V|}$ cuts and concurrent shared-source draws, plus `transfer` mass conservation.
4. **Bellman-Ford Difference-Bound Temporal Feasibility**: encodes start-time constraints $t_v - t_u \ge d_u + \text{min\_lag\_s}$ and $t_v - t_u \le d_u + \text{max\_lag\_s}$ in exact integer milliseconds (`ms`) and runs Bellman-Ford to either return a feasible non-negative schedule or extract an explicit negative-weight deadline cycle witness.

---

## 4. Anti-Reward-Hacking 4-Channel Verifiable Reward (`compute_dag_rlvr_reward`)

`compute_dag_rlvr_reward` and `ProtocolDAGRLVREnv` (`@register_env("protocol_dag_rlvr")`) emit a `RewardPacket` aligned with `posttrain/advantages.py::gdpo_advantages` and `LabPostTrainLean.gatedGDPOChannelsPermille`:

- `reward/r_schema`: valid `autolab-protocol-dag/v1` JSON or `DAG/v1` DSL syntax.
- `reward/r_rules`: deterministic unit, hygiene, and vague-abstention rule score.
- `reward/r_formal`: **hard multiplicative gate** $G \in \{0.0, 1.0\}$. Any cycle, rank inversion, Bernstein race, non-confluence, integer-nL cut underflow/overflow, Bellman-Ford deadline infeasibility, `<think>` token budget breach, or vague-trap hallucination sets $G = 0.0$, collapsing **both** `scalar = 0.0` and all four `reward/*` GDPO channels to `0.0`.
- `reward/r_dag_f1`: combines semantic node alignment F1 ($F_{1,\text{node}}$), transitive-reduction causal edge F1 ($F_{1,\text{TR}}$), and parallelism speedup + concurrent-pair preservation ($P_{\text{par}}$):
  $$r_{\text{dag\_f1}} = F_{1,\text{node}} \cdot \left(0.55 \cdot F_{1,\text{TR}} + 0.45 \cdot P_{\text{par}}\right)$$
  When ground truth contains parallel branches ($S(G^*) > 1$), a lazy sequential chain $0 \to 1 \to \dots \to n-1$ collapses $S(G_{\text{serial}}) = 1.0$ and concurrent-pair recall to $0.0$, heavily penalizing over-serialization while `r_formal` simultaneously blocks under-serialized data races.

---

## 5. CLI Usage

```powershell
# End-to-end demo (perturbation -> CEGAR compile -> formal verifier -> GDPO comparison -> 4D packing)
python -m posttrain.protocol_dag_rlvr --demo

# Verify a standalone autolab-protocol-dag/v1 JSON or DAG/v1 DSL file
python -m posttrain.protocol_dag_rlvr --verify-file path/to/protocol_dag.json
```
