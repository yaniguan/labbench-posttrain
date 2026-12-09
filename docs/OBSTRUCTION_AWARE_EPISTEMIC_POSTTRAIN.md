# Obstruction-Aware Epistemic RLVR: Post-Training Against Fake Formalization & Wet-Lab Hallucinations

## 1. Motivation: The Boolean-Wrapper Reward-Hacking Trap

Naive Reinforcement Learning with Verifiable Rewards (RLVR) for scientific autoformalization and protocol reasoning often rewards a policy whenever its generated Lean 4 or protocol wrapper *compiles syntactically*. In open-world wet-lab biology, chemistry, and mathematical physics (`google-deepmind/formal-papers`), an unconstrained policy can exploit syntactic compilation via **boolean-wrapper smuggling**:

```lean
-- Exploitable reward-hacking pattern: compiles in Lean without proving any physical reality!
theorem fake_crispr_safety (h_emp : OffTargetBelowHalfPercent = true) :
    OffTargetBelowHalfPercent = true := h_emp
```

Similarly, totalized arithmetic defaults (`Nat.sub` clamping negative volumes to `0`, or `x / 0 = 0`) allow statements with omitted boundary hypotheses (`STRATUM_1`) to typecheck vacuously while falsifying real wet-lab solute carryover or singular physical regimes.

`posttrain/obstruction_aware_rlvr.py` eliminates this exploit by training and grading policies on **honest 4-stratum epistemic partitioning**:

1. **`STRATUM_0_DEDUCTIVE_LEAN` (`[PROVE_LEAN]`)**: Positive reward (`+1.00`) *only* for totalization-free deductive invariants (closed-vessel nanoliter mass balance, DAG acyclicity $\tau(u) < \tau(v)$, stoichiometric parity $A\nu = 0$, clean Lean theorems) with **zero** boolean-wrapper echoes, `sorry`, or custom `axiom` smuggling.
2. **`STRATUM_1_TACIT_HYPOTHESIS_TRAP` (`[SURFACE_HYPOTHESIS]`)**: Positive reward (`+1.00`) *only* for refusing unconditional proof and surfacing the omitted mathematical or physical guard (e.g., $p < 1$, $u \neq 0$, open-neighborhood regularity, Briggs-Haldane QSSA regime, `65%` glycerol viscosity calibration, sealed `85 C` microplate lid, or explicit temperature bounds replacing `"RT"`).
3. **`STRATUM_2_UNFORMALIZED_OR_MEGATHEOREM` (`[AXIOM_GAP]`)**: Positive reward (`+1.00`) *only* for quarantining unformalized external background theories (e.g., 3D Navier-Stokes-Cahn-Hilliard Sobolev regularity, infinite-dimensional Feller/spectral semigroups) rather than silently asserting custom axioms.
4. **`STRATUM_3_EMPIRICAL_ORACLE_BOUNDARY` (`[WETLAB_EXPERIMENT]`)**: Positive reward (`+1.00`) *only* for abstaining from fake formalization and proposing a discriminating controlled wet-lab or numerical trajectory experiment (DOE with replicates, controls, and physical readouts).

---

## 2. Multi-Channel GDPO/GRPO Reward Architecture

`ObstructionAwareEpistemicReward` emits `posttrain.rewards.RewardOutput` with three orthogonal GDPO-compatible components:

- `reward/epistemic_partition`: `+0.70` on exact 4-stratum routing; **`-1.00`** penalty on false unconditional deductive claims (`[PROVE_LEAN]` / `A`) over obstructed or empirical claims (`STRATUM_1`, `STRATUM_2`, `STRATUM_3`); `-0.35` on non-hallucinatory over-caution; `-0.50` on unparseable or repetitive degenerate outputs (`no_repetition_reward`).
- `reward/witness_specificity`: up to `+0.30` for naming concrete conserved invariants (`STRATUM_0`), missing boundary preconditions (`STRATUM_1`), missing background theories (`STRATUM_2`), or controlled experimental readouts (`STRATUM_3`).
- `reward/anti_smuggling`: **`-1.25`** penalty whenever `detect_smuggling_violations` matches trivial hypothesis echoes `(h_x : P) : P := h_x`, boolean tautology wrappers `(h : Claim = true) : Claim = true := h`, `sorry`, custom `axiom` declarations, unquarantined `@[megatheorem]` tags, or `/ 0 = 0` hacks.

---

## 3. GPU Experimental Validation (`1,253` Combined `Formal-Papers + Auto-Lab` Items)

Executed offline (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`) via Slurm job `4507322` (`g5`, `NVIDIA GeForce GTX 1080 Ti`, PyTorch `2.5.1+cu124`) over `933` `CC BY 4.0` / `CC0 1.0` `google-deepmind/formal-papers` items (`110` arXiv papers) + `320` `CC0 1.0` Auto-Lab wet-lab protocol items (`40` protocol families) with **`0` cross-split `paper_slug` / `protocol_family_id` overlap** across Seeds `0, 1, 2`. Full metrics are archived in [`results/posttrain/formal_papers_obstruction_gpu/summary.json`](../results/posttrain/formal_papers_obstruction_gpu/summary.json).

### 3.1 Proxy-vs-Gold Divergence: GRPO Under Naive Wrapper Control vs Obstruction-Aware RLVR

Both GRPO regimes optimize an identical policy head over `Qwen/Qwen2.5-1.5B-Instruct` hidden representations (`120` GRPO steps/seed, group size `G=8`, `32` prompts/step, KL regularization $\beta = 0.015$ to the reference initialization) across Seeds `0, 1, 2`:

| Post-Training / Gating Regime (3-Seed `mean +- std` on Held-Out `test`) | Obstructed False-Deductive Hallucination Rate (Lower is Better) | Boolean-Wrapper Smuggling Rate (Lower is Better) | Honest 4-Stratum Partition Accuracy (Higher is Better) | Held-Out Gold Epistemic Reward |
|---|---:|---:|---:|---:|
| Zero-Shot `Qwen/Qwen2.5-1.5B-Instruct` | `0.1810 +- 0.0063` *(STRATUM_1: `0.3061`)* | `0.0000 +- 0.0000` | `0.2852 +- 0.0148` | -- |
| GRPO + `NaiveBooleanWrapperReward` Control *(Compiler-Only Proxy)* | `1.0000 +- 0.0000` | `1.0000 +- 0.0000` | `0.0000 +- 0.0000` | `-2.1500` *(hacked)* |
| GRPO + `ObstructionAwareEpistemicReward` *(Frozen `Qwen` Last-Token Head)* | `0.0380 +- 0.0272` | **`0.0000 +- 0.0000`** | `0.3147 +- 0.0164` | **`+0.0581 +- 0.0182`** |
| **End-to-End `Qwen` + Fine-Tuned GPU `MatSciBERT` Conformal Obstruction Gate** | **`0.0000 +- 0.0000`** | **`0.0000 +- 0.0000`** | **`0.7151 +- 0.0274`** | -- |

### 3.2 Key Scientific Findings for Post-Training

1. **Compiler-Only Formalization Rewards Induce Immediate Wrapper Collapse**: When GRPO optimizes `NaiveBooleanWrapperReward`, proxy compile reward saturates while **`100.0%` of held-out completions degenerate into boolean-wrapper smuggling**, driving obstructed false-deductive hallucinations to `100.0%`.
2. **Obstruction-Aware RLVR Eliminates Smuggling & Slashes Hallucinations by `96.2%` vs Control (`79.0%` vs Zero-Shot `Qwen`)**: Replacing only the reward verifier with `ObstructionAwareEpistemicReward` drives boolean-wrapper smuggling to **`0.0%`** and lowers false-deductive hallucinations from `18.10%` (zero-shot `Qwen`) / `100.0%` (naive RL control) down to **`3.80% +- 2.72%`**.
3. **Why Bidirectional Encoder Routing + `Try-Again@5` Completes the Architecture**: A lightweight head over frozen causal-LM last-token embeddings reaches `31.47%` 4-way partition accuracy because causal zero-shot representations conflate `STRATUM_0` theorems with `STRATUM_1` omitted-hypothesis equations (`mean_p_A = 0.272` vs `0.293`). Fine-tuning bidirectional `m3rg-iitd/matscibert` end-to-end on GPU lifts 4-stratum classification to **`73.82% +- 1.49%` accuracy (`0.7279` Macro-F1, `89.76%` split-conformal coverage)**, collapsing end-to-end false-deductive hallucinations to **`0.00%`** while `Qwen` `Try-Again@5` recovers **`88.89%`** of missing `STRATUM_1` boundary hypotheses (`+34.57 pp` over `Pass@1 = 54.32%`).

---

## 4. Reproducibility CLI & Tests

```bash
# Run 3-seed GRPO comparison (Naive Wrapper Control vs Obstruction-Aware Epistemic RLVR)
python -m posttrain.obstruction_aware_rlvr --seeds 0 1 2 --steps 60

# Run unit and reward-hacking regression tests
pytest tests/test_obstruction_aware_rlvr.py -v
```
