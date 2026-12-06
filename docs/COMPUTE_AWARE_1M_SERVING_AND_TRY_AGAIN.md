# Compute-Aware RLVR (`CISPO` + `GDPO`), Hybrid Tiered Serving Memory Model, and Multi-Turn `Try-Again@5` Self-Correction

> **Scope of the evidence.** The `1,048,576`-token (`1M`) memory and FLOP figures below come from an analytical model of a hypothetical hybrid config (`Hybrid1MArchConfig.qwen4_35b_a3b()` in `compute_aware_serving.py`); no 1M-token run was executed. The only live run used a compact runtime config on **CPU** (`device_type="cpu"`, no GPU) and streamed up to `65,536` tokens. The Try-Again@5 results are on synthetic verifiable tasks.

## 1. Motivation & Co-Design Overview

Autonomous laboratory agents and scientific co-scientists face two coupled systems bottlenecks:
1. **Long-Horizon Experimental Memory**: Multi-day instrument logs, literature tables, and multi-attempt protocol histories can approach `1M` tokens, where a dense 64-layer BF16 KV cache would need an estimated **`264.0 GiB`** (analytical), far beyond a single 24–80 GB GPU.
2. **Multi-Turn Verifier-Guided Self-Correction Without Collapse**: Standard PPO/GRPO token clipping (`min(rho * A, clip(rho) * A)`) zeros out policy gradients whenever rare reflection/pivot tokens (`"Wait"`, `"Rollback"`, `"Diagnostic:"`) surge above `1 + eps_high`, while naive multi-turn rewards suffer from Turn-1 sandbagging and full-context re-prefill overhead.

This module co-designs:
- [`posttrain/compute_aware_serving.py`](../posttrain/compute_aware_serving.py):
  - **`Hybrid1MSingleGPUEngine`**: a hybrid engine whose analytical profile uses a hypothetical `Qwen4-35B-A3B`-style config (`3:1` repeating layout: `48` **Gated DeltaNet** $O(1)$-memory linear recurrence layers + `16` **Qwen Sparse Attention (`QSA`) / `MSA2`** landmark top-$k$ `INT4` KV layers, `256`-expert Sparse MoE activating `8` routed + `1` shared `~3.8B` active parameters, zero-VRAM host-`mmap` **Per-Layer N-gram Embedding (`PLE`)**, and **Multi-Token Prediction (`MTP`)** speculative draft head) + **MiniMax-M4 `MFlashKV`** asynchronous CUDA-stream lookahead KV page prefetcher.
  - **`TieredRobotServingEngine`**: 3-tier cascade (`Tier 0` `< 1 ms` `W4A8` reflex $\to$ `Tier 1` fast `3.8B`-active + `MTP` $\to$ `Tier 2` deep thinking / `MiniMax-M4` `66B`-active escalation reusing `Tier 1`'s Gated-DeltaNet state & `INT4` KV prefix with `0` re-prefill tokens).
  - **`compute_aware_rlvr_reward` & `cispo_policy_loss`**: Anti-reward-hacking multiplicative correctness gate (`formal_verified == False -> 0.0` across all orthogonal `GDPO` channels) + MiniMax `CISPO` detached clipped importance-weight objective preserving non-zero gradients on rare self-correction pivot tokens.
- [`posttrain/try_again_sc_rl.py`](../posttrain/try_again_sc_rl.py):
  - **`CoScientistTryAgainHarness` & `MultiTurnSelfCorrectionTrainer`**: Multi-turn `(x, y_1, e_1, ..., y_5)` RL across 4 verifiable scientific domains (`wetlab_protocol_csp`, `stoichiometry_balance`, `molecular_valence_synthesis`, `protocol_dag_repair`) with anti-collapse discounted anytime reward, monotonic violation-reduction shaping, anti-sandbagging Turn-1 anchor, and Tabu repeated-error penalty.
  - **`PrefixRollbackTryAgainDecoder`**: Step-boundary state checkpointing & $O(1)$ rollback over `(prefix_tokens, deltanet_state_S, sparse_kv_cache, verifier_state)` with Tabu action masking.

```mermaid
flowchart TD
    Q["Incoming Protocol / Scientific Task x"] --> T0["Tier 0: L0 W4A8 Reflex (<1 ms, 0 GPU Tokens)"]
    T0 -- "Routine & Certified" --> R0["Return Verified Reflex"]
    T0 -- "Symbolic / OOD" --> T1["Tier 1: Qwen4-35B-A3B Fast + MTP (3:1 DeltaNet + QSA INT4 KV)"]
    T1 -- "Verified & Low Conformal Uncertainty" --> R1["Return Fast Verified Output"]
    T1 -- "Verifier Fail or High Uncertainty (Reuse S_t + INT4 KV Prefix)" --> T2["Tier 2: PrefixRollbackTryAgainDecoder (Try-Again@5 + Tabu)"]
    T2 --> V["Formal Scientific Verifier V(x, y_t) -> Diagnostic e_t"]
    V -- "Step Invalid: O(1) State Rollback" --> T2
    V -- "All Constraints Satisfied" --> R2["Certified Scientific Output"]
```

## 2. Mathematical Formulation

### 2.1 `3:1` Gated DeltaNet + `QSA` (`INT4` KV) + `MFlashKV`
Each `3:1` macro-block executes three Gated DeltaNet layers updating fixed-size recurrent state $S_t \in \mathbb{R}^{B \times H \times d_k \times d_v}$:
$$S_t = \alpha_t S_{t-1}\!\left(I - \beta_t \hat{k}_t \hat{k}_t^\top\right) + \beta_t v_t \hat{k}_t^\top, \qquad o_t = S_t q_t$$
in $O(H d_k d_v)$ time and $O(1)$ sequence memory (analytically `48.0 MiB` across all `48` layers at any length), while asynchronously prefetching top-$k$ `INT4` landmark KV pages on a dedicated CUDA stream (`MFlashKV`) ahead of the 4th (`QSA`) layer.

### 2.2 MiniMax `CISPO` + Compute-Aware `GDPO`
For behavior policy $\pi_{\text{old}}$ and current policy $\pi_\theta$:
$$\hat{\rho}_t = \operatorname{stop\_grad}\!\left(\operatorname{clip}\!\left(\exp(\log \pi_\theta(y_t \mid s_t) - \log \pi_{\text{old}}(y_t \mid s_t)),\, 1 - \epsilon_{\text{low}},\, 1 + \epsilon_{\text{high}}\right)\right)$$
$$\mathcal{L}_{\text{CISPO}}(\theta) = -\frac{1}{\sum_t m_t} \sum_t m_t \, \hat{\rho}_t \, \hat{A}_t^{\text{GDPO}} \log \pi_\theta(y_t \mid s_t)$$
Unlike PPO/GRPO token clipping, $\nabla_{\log \pi_\theta} \mathcal{L}_{\text{CISPO}} = -\hat{\rho}_t \hat{A}_t^{\text{GDPO}} \neq 0$ even when rare reflection pivot tokens (`"Wait"`, `"Rollback"`, `"Diagnostic:"`) exceed $1 + \epsilon_{\text{high}}$.

### 2.3 Anti-Collapse Multi-Turn `Try-Again@5` Objective
$$R(x, y_{1:K}) = \mathbb{I}[t^* \le K]\,\gamma^{t^* - 1} + \sum_{t=2}^{t_{\text{end}}} \alpha \frac{v_{t-1} - v_t}{\max(v_1, 1)} - \lambda_{\text{anchor}} \mathcal{P}_{\text{turn1}}(y_1, y_{1,\text{ref}}) - \beta_{\text{tabu}} \sum_{t=2}^{t_{\text{end}}} \mathbb{I}[\text{err\_sig}_t \in \mathcal{H}_{<t}]$$
with $0 < \alpha < 1 - \gamma$, guaranteeing $R(\text{Turn-1 solve}) = 1.0 > \gamma + \alpha \ge R(\text{Turn-}t\ge 2\text{ solve})$ so Turn-1 sandbagging is strictly suboptimal.

## 3. Results (`results/posttrain/compute_aware_try_again/summary.json`)

Run on a university GPU cluster node, but no usable GPU was available, so every live number below was measured on **CPU** (`device_type="cpu"`, `torch 2.11.0+cu128`, `281.9 s` total wall time).

| Pillar | Kind | Result |
|---|---|---|
| `1M`-token memory model (hypothetical `Qwen4-35B-A3B`-style config) | **Analytical only** | Sparse `INT4` KV `8.125 GiB` vs dense BF16 KV `264.0 GiB` (`32.31x`); modelled total `23.86 GiB` all-resident / `17.81 GiB` with `MFlashKV` offload. Not executed. |
| Live PyTorch streaming, compact runtime config | **Measured, CPU** | `1,024` → `65,536` tokens; DeltaNet state constant at `49,152 B`; at `65,536` tokens resident `INT4` KV `688,640 B` vs `134,219,776 B` dense-equivalent (`181.92x`); prefill `69.3 s`, decode `7.7 ms/token`. |
| Multi-turn RL on synthetic verifiable tasks (`3` seeds, `n=160` test) | Measured, CPU | CISPO `Pass@1` `37.91%` → `Temp-Resample@5` `59.38%` → `Try-Again@5` `100.00%`. PPO-Clip `Try-Again@5` is also `100.00%` and SFT `Try-Again@5` is `39.79%`, so this benchmark does not separate CISPO from PPO-Clip. |
| Prefix-rollback decoder (`40` tasks) | Measured, CPU | `0` re-prefill tokens vs `12,880` naive; `1.61x` fewer engine tokens, `1.54x` wall-clock speedup; both solve `100%`. |
| 3-tier cascade + anti-hack gate (`60` queries, `100` probes) | Measured routing, analytical FLOPs | `10.71x` modelled active-FLOP reduction vs always-Tier-2; `100/100` unverified probes get `0.0` reward. |

## 4. Reproduce & CLI Commands

```bash
# 1. Analytical 1M memory model + live CPU/GPU streaming check & 3-tier router
python -m posttrain.compute_aware_serving --seq-len 1048576

# 2. Multi-turn CISPO Try-Again@5 self-correction RL + PrefixRollbackTryAgainDecoder
python -m posttrain.try_again_sc_rl --n-per-domain 40 --rl-epochs 32

# 3. Full GPU / CPU validation suite generating summary.json
python scripts/posttrain/run_cluster_serving_and_try_again.py \
  --json-out results/posttrain/compute_aware_try_again/summary.json
```
