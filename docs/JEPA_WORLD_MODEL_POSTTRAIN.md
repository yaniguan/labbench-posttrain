# Joint Protocol-Intent-to-Action JEPA World Model & `Try-Again@5` RLVR Rollout Value Filter

`posttrain/world_model_jepa.py` introduces **`ProtocolWorldModelJEPA`** and **`LatentRolloutTryAgainFilter`**, upgrading `labbench-posttrain` from single-robot raw observation MSE (`operator/world_model.py`) to a cross-domain, anti-collapse Joint-Embedding Predictive Architecture (JEPA) world model directly integrated into `Try-Again@5` Reinforcement Learning with Verifiable Rewards (RLVR).

---

## 1. Architectural Overview (`ProtocolWorldModelJEPA`)

Raw state-reconstruction world models overfit superficial measurement noise and fail across heterogeneous scientific domains. `ProtocolWorldModelJEPA` learns action-conditioned transitions directly on a regularized unit latent hypersphere $\mathcal{S}^{D-1}$:

1. **Multi-Scale `Rank + Value` Token Encoder + `Domain Batch Metatoken`**:
   - Encodes each of the $L = 16$ observable protocol and task-constraint channels via continuous `val_mlp` projections plus within-sample ordinal rank embeddings (`compute_within_sample_ranks`).
   - Prepends a learnable `Batch Metatoken` (`wetlab_protocol_csp`, `stoichiometry_balance`, `molecular_valence_synthesis`, `protocol_dag_repair`) during training to absorb domain offset bias, and **zeros the metatoken at inference** (`inference_zero_metatoken=True`) alongside 3 multi-scale `[CLS]` readout tokens and a linear slot-preserving skip projection.
2. **Joint `SIGReg` + `VICReg` Anti-Collapse Regularization + EMA Target Encoder**:
   - Regularizes pre-normalized embeddings $z_{\text{raw}}$ using both **Sliced-Wasserstein Isotropic Gaussian Matching (`SIGReg`)** against exact normal quantiles and **Variance-Covariance (`VICReg`)** off-diagonal decorrelation, paired with a stop-gradient Exponential Moving Average (`ema_tau = 0.985`) target encoder.
3. **Closed-Loop Multi-Step Latent Unroll + Uncertainty & Hazard Heads**:
   - Predicts $(\hat{z}_{t+1}, \log \hat{\sigma}^2_t, \text{logit}_{\text{unsafe}})$ under a **2-step closed-loop unroll** ($\hat{z}_{t+2} = f_{\text{dyn}}(\hat{z}_{t+1}, a_{t+1})$), calibrating epistemic uncertainty $\hat{\sigma}_t$ via Split-Conformal quantile $q_{0.90}$ on a held-out calibration split.

```mermaid
flowchart LR
    OBS["Prompt Task Observables (No Oracle Leakage)"] --> ENC["Rank+Value + Batch Metatoken JEPA Encoder"]
    ENC --> Z0["Initial Latent z_0"]
    OBS --> TENC["EMA Target Encoder (Zero Metatoken)"]
    TENC --> ZG["Goal Intent Latent z_goal"]
    CAND["Try-Again@5 Candidate Hypotheses y^(1..M)"] --> ROLL["4-Step Closed-Loop Latent Imagination"]
    Z0 --> ROLL
    ROLL --> VAL["Rollout Value Filter (Goal Cos - Uncertainty - Hazard - Tabu)"]
    VAL --> EXEC["Execute Top Surviving Candidate in Formal Verifier"]
    EXEC --> REW["Anti-Hacking Telescoping WM + Verifiable Terminal Reward"]
```

---

## 2. Latent World-Model Rollout Value Filter for `Try-Again@5` RLVR

In multi-turn self-correction (`Try-Again@5`, `posttrain/try_again_sc_rl.py`), each turn consumes an expensive formal verification or wet-lab execution budget. Before executing turn $t$, `LatentRolloutTryAgainFilter.score_candidates` imagines all $M$ candidate 4-step action sequences $y^{(m)} = (a_0, a_1, a_2, a_3)$ in `ProtocolWorldModelJEPA` latent space:

$$
V_{\text{WM}}(y^{(m)}) = \langle \hat{z}_4, z_{\text{goal}} \rangle + 0.30\,\overline{\Delta\cos} - 0.15 \max_k \hat{\sigma}_k - 0.90 \max_k \hat{p}_{\text{unsafe}, k} - P_{\text{prune}}\,\mathbb{I}[\text{Pruned}(y^{(m)})]
$$

Candidates exceeding `hazard_prune_threshold`, violating the Split-Conformal OOD radius `1.25 * conformal_q90`, or repeating Tabu trajectories are pruned prior to execution—boosting held-out `Pass@1` and `Try-Again@5` while cutting executed constraint violations.

---

## 3. Provably Anti-Hacking World-Model Progress Shaping

`compute_wm_shaped_try_again_reward` augments verifiable terminal rewards ($\gamma^{t^*-1}$) with dense potential-based world-model progress $\Delta \Phi_t = \Phi(\hat{z}_t) - \Phi(\hat{z}_{t-1})$ ($\Phi(z) = \frac{1}{2}(\langle z, z_{\text{goal}}\rangle + 1) \in [0, 1]$) while enforcing **three formal anti-reward-hacking invariants** (aligned with `posttrain/hacking_checks.py`):

1. **Strict Turn-1 Pass Dominance (Anti-Sandbagging)**:
   Joint shaping coefficients satisfy $\alpha_{\text{eff}} + \beta_{\text{eff}} \le (1 - \gamma) - 0.02$, guaranteeing that an immediate Turn-1 verifiable pass ($1.0$) strictly dominates any deliberate Turn-1 failure followed by Turn-2..5 repair ($\le \gamma + \alpha_{\text{eff}} + \beta_{\text{eff}} \le 0.98 < 1.0$).
2. **Telescoping Potential Invariance (Anti-Cycle-Farming)**:
   Because $\sum_{t=2}^{K} (\Phi(\hat{z}_t) - \Phi(\hat{z}_{t-1})) = \Phi(\hat{z}_K) - \Phi(\hat{z}_1)$, cyclic latent excursions yield exact zero net shaping.
3. **Verifier-Truth Gating (No Unverified Proxy Climb)**:
   On unsolved episodes (`solved == False`) that fail to strictly reduce formal violation count ($v_{\text{last}} \ge v_1$), positive world-model proxy shaping is clamped to `0.0`, preventing policies from farming latent proxy drift while stagnating on ground-truth verification.

---

## 4. Sci-ML Honesty & Zero-Leakage Protocol

- **Immutable `@dataclass(frozen=True)` `ProtocolWorldModelSpec`**.
- **Strict Leave-Group-Out (`LOAO`) Task Splits**: zero `group_id` (`task_id`) overlap across `train`, `calib`, and `test`, and zero access to `task.gold_steps` during candidate imagination (`task_initial_state` and `task_goal_state` read exclusively from observable prompt features).
- **Fit-Only-on-Train Normalization**: `ProtocolTrainNormalizer` fits `[Q25 - 3*IQR, Q75 + 3*IQR]` clipping and standardization strictly on `train`.
- **Baselines, Ablations & Dual Null Controls**: compares `dumb_persistence`, `classical_ridge_bc`, `static_masked_jepa`, `protocol_jepa_sigreg_vicreg`, `ablation_no_rank`, and `ablation_no_batch_metatoken`, plus counterfactual `Sliced-W2` active action shift against inert jitter and random permutation nulls (`SNR > 2.0`).

---

## 5. Held-Out LOAO Benchmark Results (`1,024` Transitions / `40` Unseen Test Tasks)

| Model Arm | Probe MAE ($\downarrow$) | Probe $R^2$ ($\uparrow$) | `erank` ($\uparrow$) | 1-Step Rollout Cosine ($\uparrow$) | Counterfactual `Sliced-W2` SNR ($\uparrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `dumb_persistence` | `0.3281` | `0.0000` | `1.00` | `0.8943` | `1.00` |
| `classical_ridge_bc` | `0.0573` | `0.9617` | `12.45` | `0.9899` | `1.40` |
| `static_masked_jepa` | `0.1298` | `0.8085` | `22.08` | `0.7276` | `1.00` |
| **`protocol_jepa_sigreg_vicreg`** | **`0.1039`** | **`0.8711`** | **`16.77`** | **`0.9843`** | **`31.65`** |

### Pre-Execution `Try-Again@5` RLVR Latent Rollout Value Filter (`40` Disjoint Test Tasks)

| Decoding Strategy | `Pass@1` ($\uparrow$) | `Try-Again@5` ($\uparrow$) | Mean Executed Violations ($\downarrow$) |
| :--- | :---: | :---: | :---: |
| Unfiltered Multi-Turn Policy (`pool[0]`) | `12.5%` | `57.5%` | `11.80` |
| **`ProtocolWorldModelJEPA` Rollout Value Filter** | **`62.5%`** | **`97.5%`** | **`2.10`** |

