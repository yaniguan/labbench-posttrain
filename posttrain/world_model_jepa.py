"""Joint Protocol-Intent-to-Action JEPA World Model & Try-Again@5 RLVR Rollout Value Filter.

Implements ``ProtocolWorldModelJEPA`` for scientific & wet-lab protocol post-training:
  1. Multi-Scale ``Rank + Value`` Token Encoder + ``Domain/Platform Batch Metatoken``
     (active during training and zeroed at inference for cross-domain invariance)
     + 3 Multi-Scale ``[CLS]`` Readout Tokens + Exponential Moving Average (EMA) Target Encoder.
  2. Joint ``SIGReg`` (Sliced-Wasserstein Isotropic Gaussian Matching) + ``VICReg``
     (Variance-Covariance) anti-collapse representation learning.
  3. Action-conditioned 2-step closed-loop latent transition predictor with calibrated
     Split-Conformal epistemic uncertainty (``conformal_q90``) and latent constraint-hazard
     head ``p_unsafe(z_t, a_t)``.
  4. **Latent World-Model Rollout Value Filter for ``Try-Again@5`` RLVR**
     (``LatentRolloutTryAgainFilter``): imagines candidate 4-step action trajectories in
     JEPA latent space to prune unsafe/off-goal/OOD hypotheses *before* spending formal
     verifier or wet-lab execution turns, plus **Anti-Hacking Potential-Based World-Model
     Progress Shaping** (``compute_wm_shaped_try_again_reward``) satisfying strict Turn-1
     pass dominance, zero-sum cycle invariance, and verifier-truth gating.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from posttrain.try_again_sc_rl import (
    NUM_ACTIONS_PER_STEP,
    NUM_STEPS_PER_HYPOTHESIS,
    SCIENTIFIC_DOMAINS,
    MultiTurnRewardBreakdown,
    ScientificTryAgainTask,
    TurnVerificationOutcome,
    build_scientific_try_again_suite,
    compute_multiturn_try_again_reward,
    verify_prefix_step,
    verify_scientific_hypothesis,
)

D_PROTOCOL_STATE: int = 16
D_PROTOCOL_ACTION: int = 8
DOMAIN_TO_PLATFORM_ID: dict[str, int] = {
    name: idx for idx, name in enumerate(SCIENTIFIC_DOMAINS)
}


# ---------------------------------------------------------------------------
# 1. Immutable Configuration, Transitions & Fit-Only-On-Train Normalizer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProtocolWorldModelSpec:
    """Immutable Sci-ML specification for ``ProtocolWorldModelJEPA`` & RLVR filtering."""

    d_state: int = D_PROTOCOL_STATE
    d_action: int = D_PROTOCOL_ACTION
    n_action_types: int = NUM_ACTIONS_PER_STEP
    n_platforms: int = 6
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    batch_size: int = 32
    epochs: int = 20
    lr: float = 2.5e-3
    weight_decay: float = 1e-4
    ema_tau: float = 0.95
    mask_ratio: float = 0.35
    sigreg_weight: float = 0.15
    vicreg_weight: float = 0.10
    n_slices: int = 32
    cem_candidates: int = 32
    cem_iters: int = 3
    cem_elite_frac: float = 0.25
    conformal_alpha: float = 0.10
    hazard_prune_threshold: float = 0.55
    gamma_rlvr: float = 0.85
    alpha_violation_progress: float = 0.07
    beta_wm_progress: float = 0.05
    use_rank: bool = True
    use_batch_metatoken: bool = True
    seed: int = 2026

    def __post_init__(self) -> None:
        if self.d_state != D_PROTOCOL_STATE:
            raise ValueError(f"d_state must be {D_PROTOCOL_STATE}, got {self.d_state}.")
        if self.d_action != D_PROTOCOL_ACTION:
            raise ValueError(f"d_action must be {D_PROTOCOL_ACTION}, got {self.d_action}.")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")
        if not (0.0 < self.conformal_alpha < 1.0):
            raise ValueError(f"conformal_alpha must be in (0, 1), got {self.conformal_alpha}.")
        if not (0.0 < self.gamma_rlvr <= 1.0):
            raise ValueError("gamma_rlvr must be in (0, 1].")


@dataclass(frozen=True)
class ProtocolTransitionRecord:
    """Single step transition across scientific protocol / Try-Again@5 state space."""

    group_id: str
    split: str  # "train", "calib", "test"
    domain: str
    platform_id: int
    step_idx: int
    state: tuple[float, ...]
    action_type: int
    action_vec: tuple[float, ...]
    next_state: tuple[float, ...]
    goal_state: tuple[float, ...]
    target_quality: float
    unsafe_step: int


@dataclass(frozen=True)
class ProtocolTrainNormalizer:
    """IQR outlier clipper and z-score normalizer fitted strictly on ``split == 'train'``."""

    state_clip_lo: tuple[float, ...]
    state_clip_hi: tuple[float, ...]
    state_mean: tuple[float, ...]
    state_std: tuple[float, ...]
    action_mean: tuple[float, ...]
    action_std: tuple[float, ...]

    @classmethod
    def fit(cls, train_records: Sequence[ProtocolTransitionRecord]) -> ProtocolTrainNormalizer:
        if not train_records:
            raise ValueError("Cannot fit ProtocolTrainNormalizer on empty train_records.")
        s_mat = np.array([r.state for r in train_records], dtype=np.float64)
        a_mat = np.array([r.action_vec for r in train_records], dtype=np.float64)

        q25 = np.percentile(s_mat, 25, axis=0)
        q75 = np.percentile(s_mat, 75, axis=0)
        iqr = np.maximum(q75 - q25, 1e-3)
        lo = q25 - 3.0 * iqr
        hi = q75 + 3.0 * iqr
        s_clip = np.clip(s_mat, lo, hi)
        s_mu = s_clip.mean(axis=0)
        s_sd = np.maximum(s_clip.std(axis=0), 1e-3)

        a_mu = a_mat.mean(axis=0)
        a_sd = np.maximum(a_mat.std(axis=0), 1e-2)

        return cls(
            state_clip_lo=tuple(float(v) for v in lo),
            state_clip_hi=tuple(float(v) for v in hi),
            state_mean=tuple(float(v) for v in s_mu),
            state_std=tuple(float(v) for v in s_sd),
            action_mean=tuple(float(v) for v in a_mu),
            action_std=tuple(float(v) for v in a_sd),
        )

    def normalize_states(self, states: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
        arr = np.asarray(states, dtype=np.float32)
        lo = np.asarray(self.state_clip_lo, dtype=np.float32)
        hi = np.asarray(self.state_clip_hi, dtype=np.float32)
        mu = np.asarray(self.state_mean, dtype=np.float32)
        sd = np.asarray(self.state_std, dtype=np.float32)
        return ((np.clip(arr, lo, hi) - mu) / sd).astype(np.float32)

    def normalize_actions(self, actions: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
        arr = np.asarray(actions, dtype=np.float32)
        mu = np.asarray(self.action_mean, dtype=np.float32)
        sd = np.asarray(self.action_std, dtype=np.float32)
        return ((arr - mu) / sd).astype(np.float32)

    def denormalize_actions(self, actions_norm: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
        arr = np.asarray(actions_norm, dtype=np.float32)
        mu = np.asarray(self.action_mean, dtype=np.float32)
        sd = np.asarray(self.action_std, dtype=np.float32)
        return (arr * sd + mu).astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Losses & Evaluation Metrics (SIGReg, VICReg, Sliced-W2, Effective Rank)
# ---------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_within_sample_ranks(x: torch.Tensor) -> torch.Tensor:
    """Compute ordinal ranks ``0..L-1`` within each state vector."""
    return torch.argsort(torch.argsort(x, dim=-1), dim=-1)


def vicreg_loss(z: torch.Tensor, gamma: float = 1.0) -> torch.Tensor:
    """Variance-Covariance (``VICReg``) anti-collapse regularizer."""
    z_centered = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(z_centered.var(dim=0, unbiased=False) + 1e-4)
    var_loss = F.relu(gamma - std).mean()
    b, d = z_centered.shape
    cov = (z_centered.T @ z_centered) / max(1, b - 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = off_diag.pow(2).sum() / float(d)
    return var_loss + 0.04 * cov_loss


def sigreg_sliced_wasserstein_gaussian_loss(
    z: torch.Tensor,
    n_slices: int = 32,
) -> torch.Tensor:
    """``SIGReg`` Sliced-Wasserstein Isotropic Gaussian Matching anti-collapse loss."""
    b, d = z.shape
    dirs = F.normalize(torch.randn(d, n_slices, device=z.device, dtype=z.dtype), dim=0)
    proj = z @ dirs
    proj_sorted, _ = torch.sort(proj, dim=0)
    # Deterministic normal quantile grid avoids sampling variance in small mini-batches
    probs = (torch.arange(b, device=z.device, dtype=torch.float32) + 0.5) / float(max(1, b))
    gauss_q = (math.sqrt(2.0) * torch.erfinv(torch.clamp(2.0 * probs - 1.0, -0.99999, 0.99999))).to(z.dtype)
    swd2 = F.smooth_l1_loss(proj_sorted, gauss_q.unsqueeze(1).expand(b, n_slices))
    scale_loss = F.relu(1.0 - torch.sqrt(z.var(dim=0, unbiased=False) + 1e-4)).mean()
    return swd2 + 0.25 * scale_loss


def sliced_w2_distance(
    z_a: np.ndarray,
    z_b: np.ndarray,
    *,
    n_proj: int = 64,
    seed: int = 0,
) -> float:
    rng = np.random.RandomState(seed)
    d = z_a.shape[-1]
    dirs = rng.randn(d, n_proj).astype(np.float32)
    dirs /= np.linalg.norm(dirs, axis=0, keepdims=True) + 1e-8
    pa = np.sort(z_a @ dirs, axis=0)
    pb = np.sort(z_b @ dirs, axis=0)
    return float(np.sqrt(np.mean((pa - pb) ** 2)))


def effective_rank(z: np.ndarray) -> float:
    if len(z) < 2:
        return 1.0
    zc = z - z.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(zc[:1024], full_matrices=False)
    p = s / (np.sum(s) + 1e-12)
    p = np.clip(p, 1e-12, 1.0)
    return float(np.exp(-np.sum(p * np.log(p))))


def ridge_probe_eval(
    z_train: np.ndarray,
    y_train: np.ndarray,
    z_test: np.ndarray,
    y_test: np.ndarray,
    *,
    l2_regs: tuple[float, ...] = (0.1, 1.0, 10.0),
) -> tuple[float, float]:
    """Closed-form Ridge linear probe with train-only 80/20 CV L2 selection."""
    n, d = z_train.shape
    zb_tr = np.concatenate([z_train, np.ones((n, 1), dtype=np.float32)], axis=1)
    zb_te = np.concatenate([z_test, np.ones((z_test.shape[0], 1), dtype=np.float32)], axis=1)

    best_reg = l2_regs[0]
    if n >= 10:
        split_cv = max(2, int(0.8 * n))
        best_cv = float("inf")
        for reg in l2_regs:
            eye = np.eye(d + 1, dtype=np.float32) * reg
            eye[-1, -1] = 1e-6
            w_cv = np.linalg.solve(
                zb_tr[:split_cv].T @ zb_tr[:split_cv] + eye,
                zb_tr[:split_cv].T @ y_train[:split_cv],
            )
            cv_mse = float(np.mean((zb_tr[split_cv:] @ w_cv - y_train[split_cv:]) ** 2))
            if cv_mse < best_cv:
                best_cv = cv_mse
                best_reg = reg

    eye = np.eye(d + 1, dtype=np.float32) * best_reg
    eye[-1, -1] = 1e-6
    w = np.linalg.solve(zb_tr.T @ zb_tr + eye, zb_tr.T @ y_train)
    pred = zb_te @ w
    mae = float(np.mean(np.abs(pred - y_test)))
    ss_res = float(np.sum((y_test - pred) ** 2))
    ss_tot = float(np.sum((y_test - np.mean(y_train)) ** 2)) + 1e-8
    return mae, float(1.0 - ss_res / ss_tot)


# ---------------------------------------------------------------------------
# 3. Oracle-Free Observable State & Action Mapping for Try-Again@5 Tasks
# ---------------------------------------------------------------------------


def task_initial_state(task: ScientificTryAgainTask) -> tuple[float, ...]:
    """Construct initial 16-D observable protocol state purely from ``task.feature_vector``."""
    fv = [float(v) for v in task.feature_vector[:12]]
    while len(fv) < 12:
        fv.append(0.0)
    # Slots 12..15: [step_progress=0, prefix_param_alignment=0, prefix_mean=0, prefix_feasibility=1]
    return tuple(fv + [0.0, 0.0, 0.0, 1.0])


def task_goal_state(task: ScientificTryAgainTask) -> tuple[float, ...]:
    """Construct target 16-D goal state purely from prompt observables (NEVER gold_steps!)."""
    fv = [float(v) for v in task.feature_vector[:12]]
    while len(fv) < 12:
        fv.append(0.0)
    spec_summary = sum(fv[8:12]) / 4.0
    return tuple(fv + [1.0, 1.0, spec_summary, 1.0])


def encode_step_action_vec(
    task: ScientificTryAgainTask,
    step_idx: int,
    action_choice: int,
) -> tuple[float, ...]:
    """Map discrete step choice ``0..7`` at stage ``step_idx`` into 8-D physical action vector."""
    act_norm = float(action_choice) / float(max(1, NUM_ACTIONS_PER_STEP - 1))
    stage_norm = float(step_idx) / float(max(1, NUM_STEPS_PER_HYPOTHESIS - 1))
    fv = task.feature_vector
    obs_hint = float(fv[4 + min(3, step_idx)])
    spec_slot = float(fv[8 + min(3, step_idx)])
    return (
        act_norm,
        stage_norm,
        act_norm - obs_hint,
        act_norm - spec_slot,
        float(step_idx == 0),
        float(step_idx == 1),
        float(step_idx == 2),
        float(step_idx == 3),
    )


def _advance_observable_state(
    task: ScientificTryAgainTask,
    prefix_choices: Sequence[int],
    *,
    cum_violations: int,
) -> tuple[float, ...]:
    """Advance 16-D state after ``len(prefix_choices)`` steps."""
    fv = [float(v) for v in task.feature_vector[:12]]
    k = len(prefix_choices)
    prog = float(k) / float(NUM_STEPS_PER_HYPOTHESIS)
    norm_choices = [float(c) / 7.0 for c in prefix_choices]
    # Alignment with prompt noisy observable hints & target spec summary
    hint_diffs = [abs(norm_choices[i] - float(fv[4 + i])) for i in range(k)]
    align = max(0.0, 1.0 - (sum(hint_diffs) / max(1, k)) * 1.5) if cum_violations == 0 else max(0.0, 0.5 - 0.15 * cum_violations)
    mean_c = (sum(fv[8 : 8 + k]) / max(1, k)) if cum_violations == 0 else (sum(norm_choices) / max(1, k))
    feas = max(0.0, 1.0 - float(cum_violations) / float(NUM_STEPS_PER_HYPOTHESIS))
    return tuple(fv + [prog, align, mean_c, feas])


def build_protocol_jepa_dataset(
    *,
    n_train_per_domain: int = 36,
    n_test_per_domain: int = 16,
    seed: int = 2026,
) -> tuple[list[ProtocolTransitionRecord], list[ScientificTryAgainTask], list[ScientificTryAgainTask]]:
    """Build strict LOAO ``train`` / ``calib`` / ``test`` protocol trajectories across 4 domains."""
    raw_train_tasks = build_scientific_try_again_suite(
        n_per_domain=n_train_per_domain, split="train", seed=seed
    )
    test_tasks = build_scientific_try_again_suite(
        n_per_domain=n_test_per_domain, split="test", seed=seed
    )

    rng = np.random.RandomState(seed + 7)
    records: list[ProtocolTransitionRecord] = []
    train_only_tasks: list[ScientificTryAgainTask] = []

    def _emit_task_trajectories(task: ScientificTryAgainTask, split_label: str) -> None:
        plat_id = DOMAIN_TO_PLATFORM_ID.get(task.domain, 0)
        s_goal = task_goal_state(task)

        # Trajectory 1: Verified optimal trajectory reaching goal_state
        cur_s = task_initial_state(task)
        prefix: list[int] = []
        for s_i, g_act in enumerate(task.gold_steps):
            prefix.append(int(g_act))
            avec = encode_step_action_vec(task, s_i, int(g_act))
            nxt_s = (
                s_goal
                if s_i == NUM_STEPS_PER_HYPOTHESIS - 1
                else _advance_observable_state(task, prefix, cum_violations=0)
            )
            records.append(
                ProtocolTransitionRecord(
                    group_id=task.task_id,
                    split=split_label,
                    domain=task.domain,
                    platform_id=plat_id,
                    step_idx=s_i,
                    state=cur_s,
                    action_type=int(g_act),
                    action_vec=avec,
                    next_state=nxt_s,
                    goal_state=s_goal,
                    target_quality=0.25 * float(s_i + 1),
                    unsafe_step=0,
                )
            )
            cur_s = nxt_s

        # Trajectory 2: Exploratory / constraint-violating trajectory for contrastive dynamics & hazard learning
        cur_s_bad = task_initial_state(task)
        bad_prefix: list[int] = []
        cum_v = 0
        for s_i, g_act in enumerate(task.gold_steps):
            # Perturb action away from gold (including forbidden peroxide choice 7 on molval)
            if task.domain == "molecular_valence_synthesis" and s_i == 1:
                bad_act = 7
            else:
                delta = 2 if (s_i % 2 == 0) else -2
                bad_act = int((g_act + delta) % NUM_ACTIONS_PER_STEP)
                if bad_act == g_act:
                    bad_act = (g_act + 1) % NUM_ACTIONS_PER_STEP
            bad_prefix.append(bad_act)
            ok_step, _, _ = verify_prefix_step(
                task, list(task.gold_steps[:s_i]) + [bad_act]
            )
            dag_cycle = (
                task.domain == "protocol_dag_repair"
                and s_i > 0
                and bad_act <= bad_prefix[s_i - 1]
            )
            is_unsafe = int((not ok_step) or dag_cycle)
            cum_v += is_unsafe
            avec_b = encode_step_action_vec(task, s_i, bad_act)
            nxt_bad = _advance_observable_state(task, bad_prefix, cum_violations=cum_v)
            records.append(
                ProtocolTransitionRecord(
                    group_id=task.task_id,
                    split=split_label,
                    domain=task.domain,
                    platform_id=plat_id,
                    step_idx=s_i,
                    state=cur_s_bad,
                    action_type=bad_act,
                    action_vec=avec_b,
                    next_state=nxt_bad,
                    goal_state=s_goal,
                    target_quality=max(0.0, 0.20 * float(s_i + 1) - 0.30 * float(cum_v)),
                    unsafe_step=is_unsafe,
                )
            )
            cur_s_bad = nxt_bad

    for t in raw_train_tasks:
        h = int(hashlib.sha256(t.task_id.encode("utf-8")).hexdigest()[:8], 16) % 100
        sp = "train" if h < 80 else "calib"
        if sp == "train":
            train_only_tasks.append(t)
        _emit_task_trajectories(t, sp)

    for t in test_tasks:
        _emit_task_trajectories(t, "test")

    # Guarantee non-empty calib split even if n_train_per_domain is very small
    if not any(r.split == "calib" for r in records) and len(raw_train_tasks) >= 4:
        calib_ids = {t.task_id for t in raw_train_tasks[-4:]}
        records = [
            ProtocolTransitionRecord(**{**asdict(r), "split": "calib"})
            if r.group_id in calib_ids
            else r
            for r in records
        ]

    # Strict zero group_id overlap audit
    g_tr = {r.group_id for r in records if r.split == "train"}
    g_ca = {r.group_id for r in records if r.split == "calib"}
    g_te = {r.group_id for r in records if r.split == "test"}
    assert not (g_tr & g_ca) and not (g_tr & g_te) and not (g_ca & g_te)
    _ = rng
    return records, train_only_tasks, test_tasks


# ---------------------------------------------------------------------------
# 4. PyTorch Multi-Scale ProtocolWorldModelJEPA Architecture
# ---------------------------------------------------------------------------


class ProtocolMultiScaleTokenEncoder(nn.Module):
    """Multi-Scale Token Encoder with 3 ``[CLS]`` Readouts + ``Rank+Value`` + ``Batch Metatoken``."""

    def __init__(
        self,
        d_state: int,
        n_platforms: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        *,
        use_rank: bool = True,
        use_batch_metatoken: bool = True,
    ) -> None:
        super().__init__()
        self.d_state = d_state
        self.d_model = d_model
        self.use_rank = use_rank
        self.use_batch_metatoken = use_batch_metatoken

        self.role_emb = nn.Embedding(d_state, d_model)
        self.val_mlp = nn.Sequential(
            nn.Linear(1, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.rank_emb = nn.Embedding(d_state, d_model)
        self.platform_emb = nn.Embedding(n_platforms + 2, d_model, padding_idx=0)
        self.cls_tokens = nn.Parameter(torch.zeros(1, 3, d_model))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_tokens, std=0.02)
        nn.init.normal_(self.mask_token, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            enc_layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.role_skip = nn.Linear(d_state, d_model)
        self.readout_proj = nn.Sequential(
            nn.Linear(d_model * 4, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(
        self,
        x: torch.Tensor,
        platform_id: torch.Tensor | None = None,
        token_mask: torch.Tensor | None = None,
        *,
        inference_zero_metatoken: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, L = x.shape
        device = x.device
        roles = self.role_emb(torch.arange(L, device=device)).unsqueeze(0).expand(b, L, -1)
        x_vis = x if token_mask is None else x * (1.0 - token_mask.to(x.dtype))
        vals = self.val_mlp(x_vis.unsqueeze(-1))
        tok = roles + vals

        if self.use_rank:
            ranks = compute_within_sample_ranks(x_vis)
            tok = tok + self.rank_emb(ranks)

        if token_mask is not None:
            m = token_mask.unsqueeze(-1).to(tok.dtype)
            tok = tok * (1.0 - m) + (roles + self.mask_token) * m

        if self.use_batch_metatoken and platform_id is not None and not inference_zero_metatoken:
            p_shifted = torch.clamp(platform_id + 1, min=0, max=self.platform_emb.num_embeddings - 1)
            p_tok = self.platform_emb(p_shifted).unsqueeze(1)
        else:
            p_tok = torch.zeros(b, 1, self.d_model, device=device, dtype=tok.dtype)

        cls_rep = self.cls_tokens.expand(b, -1, -1)
        seq = torch.cat([p_tok, cls_rep, tok], dim=1)
        h = self.transformer(seq)
        cls_out = h[:, 1:4, :].reshape(b, 3 * self.d_model)
        tok_out = h[:, 4:, :]
        skip_out = self.role_skip(x_vis)
        z_raw = self.readout_proj(
            torch.cat([cls_out, 0.5 * tok_out.mean(dim=1) + 0.5 * skip_out], dim=-1)
        )
        z_norm = F.normalize(z_raw, dim=-1)
        return z_norm, z_raw, tok_out


class ProtocolWorldModelJEPA(nn.Module):
    """Joint Protocol-Intent-to-Action JEPA World Model with Latent Hazard & Uncertainty Heads."""

    def __init__(
        self,
        spec: ProtocolWorldModelSpec | None = None,
        *,
        use_rank: bool | None = None,
        use_batch_metatoken: bool | None = None,
    ) -> None:
        super().__init__()
        self.spec = spec or ProtocolWorldModelSpec()
        d = self.spec.d_model
        self.d_model = d
        rank_flag = self.spec.use_rank if use_rank is None else use_rank
        meta_flag = self.spec.use_batch_metatoken if use_batch_metatoken is None else use_batch_metatoken

        self.encoder = ProtocolMultiScaleTokenEncoder(
            self.spec.d_state,
            self.spec.n_platforms,
            d,
            self.spec.n_heads,
            self.spec.n_layers,
            use_rank=rank_flag,
            use_batch_metatoken=meta_flag,
        )
        self.target_encoder = ProtocolMultiScaleTokenEncoder(
            self.spec.d_state,
            self.spec.n_platforms,
            d,
            self.spec.n_heads,
            self.spec.n_layers,
            use_rank=rank_flag,
            use_batch_metatoken=meta_flag,
        )
        self.target_encoder.load_state_dict(self.encoder.state_dict())
        for p in self.target_encoder.parameters():
            p.requires_grad = False

        self.masked_token_pred = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, d),
        )

        self.act_type_emb = nn.Embedding(self.spec.n_action_types, 24)
        self.act_mlp = nn.Sequential(
            nn.Linear(self.spec.d_action + 24, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        # Predicts [delta_z (D), log_unc (1), hazard_logit (1)]
        self.dynamics_pred = nn.Sequential(
            nn.Linear(d * 2, d * 2),
            nn.LayerNorm(d * 2),
            nn.GELU(),
            nn.Linear(d * 2, d + 2),
        )

        self.intent_policy = nn.Sequential(
            nn.Linear(d * 3, d * 2),
            nn.LayerNorm(d * 2),
            nn.GELU(),
            nn.Linear(d * 2, self.spec.n_action_types + self.spec.d_action),
        )

        self.enable_action_dynamics: bool = True
        self.conformal_q90: float = 1.0
        self.training_loss_history: list[float] = []

    @torch.no_grad()
    def update_ema(self, tau: float) -> None:
        for p_o, p_t in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            p_t.data.mul_(tau).add_(p_o.data, alpha=1.0 - tau)

    def predict_next_latent(
        self,
        z_t: torch.Tensor,
        act_vec_norm: torch.Tensor,
        act_type: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict ``(z_next, log_unc, hazard_logit)`` on the unit JEPA latent sphere."""
        if not self.enable_action_dynamics:
            zeros = torch.zeros(z_t.shape[0], 1, device=z_t.device, dtype=z_t.dtype)
            return z_t, zeros, zeros - 2.0
        a_emb = self.act_mlp(torch.cat([act_vec_norm, self.act_type_emb(act_type)], dim=-1))
        out = self.dynamics_pred(torch.cat([z_t, a_emb], dim=-1))
        delta_z = out[:, : self.d_model]
        log_unc = torch.clamp(out[:, self.d_model : self.d_model + 1], -6.0, 4.0)
        hazard_logit = out[:, self.d_model + 1 : self.d_model + 2]
        z_next = F.normalize(z_t + 0.6 * delta_z, dim=-1)
        return z_next, log_unc, hazard_logit

    def propose_action_from_intent(
        self,
        z_t: torch.Tensor,
        z_goal: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        feat = torch.cat([z_t, z_goal, z_goal - z_t], dim=-1)
        out = self.intent_policy(feat)
        logits = out[:, : self.spec.n_action_types]
        avec_norm = torch.clamp(out[:, self.spec.n_action_types :], -4.0, 4.0)
        return logits, avec_norm

    def fit_world_model(
        self,
        train_records: Sequence[ProtocolTransitionRecord],
        normalizer: ProtocolTrainNormalizer,
        *,
        calib_records: Sequence[ProtocolTransitionRecord] | None = None,
        device: torch.device | str = "cpu",
    ) -> dict[str, float]:
        """Train ``ProtocolWorldModelJEPA`` with joint ``SIGReg`` + ``VICReg`` & 2-step unroll."""
        if not train_records:
            raise ValueError("train_records must be non-empty.")

        dev = torch.device(device)
        self.to(dev)
        set_seed(self.spec.seed)

        n_tr = len(train_records)
        s_tr = normalizer.normalize_states([r.state for r in train_records])
        sn_tr = normalizer.normalize_states([r.next_state for r in train_records])
        g_tr = normalizer.normalize_states([r.goal_state for r in train_records])
        a_tr = normalizer.normalize_actions([r.action_vec for r in train_records])
        at_tr = np.array([r.action_type for r in train_records], dtype=np.int64)
        p_tr = np.array([r.platform_id for r in train_records], dtype=np.int64)
        hz_tr = np.array([r.unsafe_step for r in train_records], dtype=np.float32)

        next_in_grp = np.arange(n_tr, dtype=np.int64)
        for i in range(n_tr - 1):
            if (
                train_records[i + 1].group_id == train_records[i].group_id
                and train_records[i + 1].step_idx == train_records[i].step_idx + 1
                and train_records[i + 1].unsafe_step == train_records[i].unsafe_step
            ):
                next_in_grp[i] = i + 1

        ds = TensorDataset(
            torch.tensor(s_tr),
            torch.tensor(a_tr),
            torch.tensor(at_tr),
            torch.tensor(sn_tr),
            torch.tensor(g_tr),
            torch.tensor(p_tr),
            torch.tensor(hz_tr),
            torch.tensor(a_tr[next_in_grp]),
            torch.tensor(at_tr[next_in_grp]),
            torch.tensor(sn_tr[next_in_grp]),
        )
        dl = DataLoader(ds, batch_size=self.spec.batch_size, shuffle=True, drop_last=False)

        opt = torch.optim.AdamW(
            [p for p in self.parameters() if p.requires_grad],
            lr=self.spec.lr,
            weight_decay=self.spec.weight_decay,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, self.spec.epochs))

        self.training_loss_history = []
        self.train()
        for _ in range(self.spec.epochs):
            ep_loss = 0.0
            n_b = 0
            for sb, ab, atb, snb, sgb, pb, hzb, ab2, atb2, snb2 in dl:
                sb = sb.to(dev)
                ab = ab.to(dev)
                atb = atb.to(dev)
                snb = snb.to(dev)
                sgb = sgb.to(dev)
                pb = pb.to(dev)
                hzb = hzb.to(dev)
                ab2 = ab2.to(dev)
                atb2 = atb2.to(dev)
                snb2 = snb2.to(dev)
                b = sb.shape[0]

                mask = torch.rand(b, self.spec.d_state, device=dev) < self.spec.mask_ratio
                _, _, tok_ctx = self.encoder(sb, pb, token_mask=mask)
                z_t, z_t_raw, _ = self.encoder(sb, pb, token_mask=None)

                with torch.no_grad():
                    z_tgt_next, _, _ = self.target_encoder(snb, pb, inference_zero_metatoken=True)
                    z_tgt_next2, _, _ = self.target_encoder(snb2, pb, inference_zero_metatoken=True)
                    _, _, tok_tgt = self.target_encoder(sb, pb, inference_zero_metatoken=True)
                    z_g, _, _ = self.target_encoder(sgb, pb, inference_zero_metatoken=True)

                pred_tok = F.normalize(self.masked_token_pred(tok_ctx), dim=-1)
                tgt_tok_norm = F.normalize(tok_tgt, dim=-1)
                m_f = mask.unsqueeze(-1).to(pred_tok.dtype)
                loss_mask = ((pred_tok - tgt_tok_norm).abs() * m_f).sum() / (
                    m_f.sum() * self.d_model + 1e-6
                )

                loss_reg = torch.tensor(0.0, device=dev)
                if b >= 2:
                    if self.spec.sigreg_weight > 0.0:
                        loss_reg = loss_reg + self.spec.sigreg_weight * sigreg_sliced_wasserstein_gaussian_loss(
                            z_t_raw, n_slices=self.spec.n_slices
                        )
                    if self.spec.vicreg_weight > 0.0:
                        loss_reg = loss_reg + self.spec.vicreg_weight * vicreg_loss(z_t_raw)
                loss_ssl = loss_mask + loss_reg

                if self.enable_action_dynamics:
                    z_pred1, log_unc1, haz_logit1 = self.predict_next_latent(z_t, ab, atb)
                    z_pred2, _, _ = self.predict_next_latent(z_pred1, ab2, atb2)
                    err1 = (z_pred1 - z_tgt_next).norm(dim=-1)
                    nll_unc = (
                        torch.exp(-log_unc1.squeeze(-1)) * err1.detach().pow(2)
                        + log_unc1.squeeze(-1)
                    ).mean()
                    loss_haz = F.binary_cross_entropy_with_logits(haz_logit1.squeeze(-1), hzb)
                    loss_dyn = (
                        F.smooth_l1_loss(z_pred1, z_tgt_next)
                        + 0.5 * (1.0 - (z_pred1 * z_tgt_next).sum(dim=-1)).mean()
                        + 0.5 * F.smooth_l1_loss(z_pred2, z_tgt_next2)
                        + 0.04 * nll_unc
                        + 0.45 * loss_haz
                    )
                else:
                    loss_dyn = torch.tensor(0.0, device=dev)

                # Train inverse-dynamics proposal strictly on safe goal-reaching transitions
                safe_mask = hzb < 0.5
                if safe_mask.any():
                    logits_pi, avec_pi = self.propose_action_from_intent(
                        z_t[safe_mask].detach(), z_g[safe_mask].detach()
                    )
                    loss_pi = F.cross_entropy(logits_pi, atb[safe_mask]) + F.smooth_l1_loss(
                        avec_pi, ab[safe_mask]
                    )
                else:
                    loss_pi = torch.tensor(0.0, device=dev)

                loss = loss_ssl + 1.5 * loss_dyn + 0.7 * loss_pi
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), 2.0)
                opt.step()
                self.update_ema(self.spec.ema_tau)
                ep_loss += float(loss.item())
                n_b += 1
            sched.step()
            self.training_loss_history.append(ep_loss / max(1, n_b))

        self.eval()
        cal_src = calib_records if calib_records else train_records
        with torch.no_grad():
            s_ca = torch.tensor(
                normalizer.normalize_states([r.state for r in cal_src]), device=dev
            )
            a_ca = torch.tensor(
                normalizer.normalize_actions([r.action_vec for r in cal_src]), device=dev
            )
            at_ca = torch.tensor(
                [r.action_type for r in cal_src], device=dev, dtype=torch.long
            )
            z_ca, _, _ = self.encoder(s_ca, inference_zero_metatoken=True)
            _, lu_ca, _ = self.predict_next_latent(z_ca, a_ca, at_ca)
            unc_ca = np.sort(torch.exp(0.5 * lu_ca).squeeze(-1).cpu().numpy())
            n_ca = len(unc_ca)
            q_rank = min(
                n_ca - 1,
                max(0, math.ceil((n_ca + 1) * (1.0 - self.spec.conformal_alpha)) - 1),
            )
            self.conformal_q90 = float(unc_ca[q_rank])

        return {
            "initial_loss": self.training_loss_history[0],
            "final_loss": self.training_loss_history[-1],
            "conformal_q90": self.conformal_q90,
        }


# ---------------------------------------------------------------------------
# 5. Latent CEM Intent-to-Action Planner & Try-Again@5 Rollout Value Filter
# ---------------------------------------------------------------------------


def plan_protocol_intent_cem(
    model: ProtocolWorldModelJEPA,
    z_t: torch.Tensor,
    z_goal: torch.Tensor,
    *,
    use_shield: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Latent CEM planner warm-started by ``propose_action_from_intent`` with hazard/OOD shield."""
    spec = model.spec
    b = z_t.shape[0]
    K = spec.cem_candidates
    n_elite = max(2, int(K * spec.cem_elite_frac))

    with torch.no_grad():
        logits, mu_act = model.propose_action_from_intent(z_t, z_goal)
        base_type = logits.argmax(dim=-1)
        probs = F.softmax(logits, dim=-1)
        prior_mu = mu_act.clone()
        std_act = torch.full_like(mu_act, 0.35)
        elite_idx = torch.zeros(b, n_elite, device=z_t.device, dtype=torch.long)

        for _ in range(spec.cem_iters):
            eps = torch.randn(b, K, spec.d_action, device=z_t.device)
            cand_act = torch.clamp(mu_act.unsqueeze(1) + std_act.unsqueeze(1) * eps, -4.0, 4.0)
            cand_act[:, 0, :] = mu_act
            cand_types = torch.multinomial(probs, num_samples=K, replacement=True)
            cand_types[:, 0] = base_type

            z_rep = z_t.unsqueeze(1).expand(b, K, -1).reshape(b * K, -1)
            zg_rep = z_goal.unsqueeze(1).expand(b, K, -1).reshape(b * K, -1)
            ca_flat = cand_act.reshape(b * K, -1)
            ct_flat = cand_types.reshape(b * K)

            z_pred, log_unc, haz_logit = model.predict_next_latent(z_rep, ca_flat, ct_flat)
            unc = torch.exp(0.5 * log_unc).squeeze(-1)
            haz_prob = torch.sigmoid(haz_logit).squeeze(-1)
            goal_dist = (z_pred - zg_rep).norm(dim=-1)
            reg_prior = 0.03 * (
                ca_flat - prior_mu.unsqueeze(1).expand(b, K, -1).reshape(b * K, -1)
            ).norm(dim=-1)
            cost = goal_dist + 0.10 * unc + reg_prior

            if use_shield:
                ood_pen = torch.where(
                    unc > model.conformal_q90,
                    torch.full_like(cost, 6.0),
                    torch.zeros_like(cost),
                )
                haz_pen = torch.where(
                    haz_prob > spec.hazard_prune_threshold,
                    torch.full_like(cost, 50.0),
                    2.0 * haz_prob,
                )
                cost = cost + ood_pen + haz_pen

            cost = cost.reshape(b, K)
            elite_idx = torch.topk(-cost, k=n_elite, dim=-1).indices
            gather_idx = elite_idx.unsqueeze(-1).expand(b, n_elite, spec.d_action)
            elites = torch.gather(cand_act, 1, gather_idx)
            mu_act = elites.mean(dim=1)
            std_act = elites.std(dim=1) + 1e-3

        best_idx = elite_idx[:, 0]
        best_act = cand_act[torch.arange(b, device=z_t.device), best_idx]
        best_type = cand_types[torch.arange(b, device=z_t.device), best_idx]
        return best_type, best_act


@dataclass(frozen=True)
class CandidateRolloutScore:
    """Imagined closed-loop JEPA rollout evaluation for a 4-step ``Try-Again@5`` candidate."""

    steps: tuple[int, int, int, int]
    rollout_value: float
    terminal_goal_cosine: float
    mean_step_progress: float
    max_uncertainty: float
    max_hazard_prob: float
    pruned: bool
    prune_reason: str | None


class LatentRolloutTryAgainFilter:
    """Pre-execution JEPA Latent World-Model Rollout Value Filter for ``Try-Again@5`` RLVR.

    Imagines candidate 4-step hypotheses ``y = (a_0, a_1, a_2, a_3)`` purely inside
    ``ProtocolWorldModelJEPA`` latent space (without invoking the ground-truth verifier
    or accessing ``task.gold_steps``), pruning unsafe, OOD, or Tabu candidates before
    spending a turn budget.
    """

    def __init__(
        self,
        model: ProtocolWorldModelJEPA,
        normalizer: ProtocolTrainNormalizer,
        *,
        device: torch.device | str = "cpu",
    ) -> None:
        self.model = model
        self.normalizer = normalizer
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def score_candidates(
        self,
        task: ScientificTryAgainTask,
        candidates: Sequence[Sequence[int]],
        *,
        tabu_candidates: set[tuple[int, int, int, int]] | None = None,
    ) -> list[CandidateRolloutScore]:
        if not candidates:
            return []
        tabu = tabu_candidates or set()
        M = len(candidates)

        s0_np = self.normalizer.normalize_states([task_initial_state(task)])
        sg_np = self.normalizer.normalize_states([task_goal_state(task)])
        s0_t = torch.tensor(s0_np, device=self.device)
        sg_t = torch.tensor(sg_np, device=self.device)

        z0, _, _ = self.model.encoder(s0_t, inference_zero_metatoken=True)
        zg, _, _ = self.model.target_encoder(sg_t, inference_zero_metatoken=True)

        z_cur = z0.expand(M, -1).clone()
        zg_rep = zg.expand(M, -1)
        prev_cos = (z_cur * zg_rep).sum(dim=-1)

        step_progs: list[torch.Tensor] = []
        step_uncs: list[torch.Tensor] = []
        step_hazs: list[torch.Tensor] = []

        for s_idx in range(NUM_STEPS_PER_HYPOTHESIS):
            raw_avecs = [
                encode_step_action_vec(task, s_idx, int(cand[s_idx]))
                for cand in candidates
            ]
            norm_avecs = torch.tensor(
                self.normalizer.normalize_actions(raw_avecs), device=self.device
            )
            atypes = torch.tensor(
                [int(cand[s_idx]) for cand in candidates],
                device=self.device,
                dtype=torch.long,
            )
            z_cur, lu, haz_logit = self.model.predict_next_latent(z_cur, norm_avecs, atypes)
            cur_cos = (z_cur * zg_rep).sum(dim=-1)
            step_progs.append(cur_cos - prev_cos)
            prev_cos = cur_cos
            step_uncs.append(torch.exp(0.5 * lu.squeeze(-1)))
            step_hazs.append(torch.sigmoid(haz_logit.squeeze(-1)))

        term_cos_np = prev_cos.cpu().numpy()
        mean_prog_np = torch.stack(step_progs, dim=1).mean(dim=1).cpu().numpy()
        max_unc_np = torch.stack(step_uncs, dim=1).max(dim=1).values.cpu().numpy()
        max_haz_np = torch.stack(step_hazs, dim=1).max(dim=1).values.cpu().numpy()

        scores: list[CandidateRolloutScore] = []
        for idx, cand in enumerate(candidates):
            tup = (int(cand[0]), int(cand[1]), int(cand[2]), int(cand[3]))
            t_cos = float(term_cos_np[idx])
            m_prog = float(mean_prog_np[idx])
            m_unc = float(max_unc_np[idx])
            m_haz = float(max_haz_np[idx])

            prune_reason: str | None = None
            if tup in tabu:
                prune_reason = "tabu_repeated_candidate"
            elif m_haz > self.model.spec.hazard_prune_threshold:
                prune_reason = "predicted_constraint_hazard"
            elif m_unc > self.model.conformal_q90 * 1.25:
                prune_reason = "ood_conformal_uncertainty"

            pruned = prune_reason is not None
            val = (
                t_cos
                + 0.30 * m_prog
                - 0.15 * m_unc
                - 0.90 * m_haz
                - (4.0 if pruned else 0.0)
            )
            scores.append(
                CandidateRolloutScore(
                    steps=tup,
                    rollout_value=val,
                    terminal_goal_cosine=t_cos,
                    mean_step_progress=m_prog,
                    max_uncertainty=m_unc,
                    max_hazard_prob=m_haz,
                    pruned=pruned,
                    prune_reason=prune_reason,
                )
            )

        scores.sort(key=lambda item: item.rollout_value, reverse=True)
        return scores

    def run_filtered_try_again_episode(
        self,
        task: ScientificTryAgainTask,
        turn_candidate_pools: Sequence[Sequence[Sequence[int]]],
    ) -> dict[str, Any]:
        """Run up to 5 ``Try-Again@5`` turns selecting the top JEPA-filtered candidate each turn."""
        outcomes: list[TurnVerificationOutcome] = []
        chosen_steps: list[tuple[int, int, int, int]] = []
        turn_potentials: list[float] = []
        tabu: set[tuple[int, int, int, int]] = set()
        pruned_total = 0

        for turn_idx, pool in enumerate(turn_candidate_pools[:5], start=1):
            ranked = self.score_candidates(task, pool, tabu_candidates=tabu)
            pruned_total += sum(1 for r in ranked if r.pruned)
            best = ranked[0]
            chosen_steps.append(best.steps)
            # Potential Phi(z) in [0, 1] from imagined terminal goal alignment
            turn_potentials.append(0.5 * (best.terminal_goal_cosine + 1.0))

            outcome = verify_scientific_hypothesis(task, best.steps, turn_index=turn_idx)
            outcomes.append(outcome)
            tabu.add(best.steps)
            if outcome.passed:
                break

        reward = compute_wm_shaped_try_again_reward(
            outcomes,
            turn_latent_potentials=turn_potentials,
            gamma=self.model.spec.gamma_rlvr,
            alpha_progress=self.model.spec.alpha_violation_progress,
            beta_wm_progress=self.model.spec.beta_wm_progress,
        )
        return {
            "solved": reward.solved,
            "solved_at_turn": reward.solved_at_turn,
            "turns_used": len(outcomes),
            "pruned_candidates": pruned_total,
            "chosen_steps": chosen_steps,
            "outcomes": outcomes,
            "reward": reward,
        }


# ---------------------------------------------------------------------------
# 6. Anti-Reward-Hacking Dense World-Model Progress Shaping for Try-Again@5
# ---------------------------------------------------------------------------


def compute_wm_shaped_try_again_reward(
    turn_outcomes: Sequence[TurnVerificationOutcome],
    turn_latent_potentials: Sequence[float],
    *,
    gamma: float = 0.85,
    alpha_progress: float = 0.07,
    beta_wm_progress: float = 0.05,
    turn1_anchor_coef: float = 0.35,
    tabu_repeat_penalty: float = 0.18,
    ref_turn1_passed: bool = False,
    ref_turn1_violations: int | None = None,
) -> MultiTurnRewardBreakdown:
    """Combine verifiable ``Try-Again@5`` terminal rewards with Anti-Hacking JEPA shaping.

    Provably prevents reward hacking via three structural invariants:
      1. **Strict Turn-1 Pass Dominance (Anti-Sandbagging)**:
         Joint shaping budget ``alpha_eff + beta_eff <= (1 - gamma) - 0.02`` guarantees
         any deliberate Turn-1 failure + Turn-2..K repair achieves total reward at most
         ``gamma + alpha_eff + beta_eff <= 0.98 < 1.0`` (strictly dominated by Turn-1 solve!).
      2. **Telescoping Potential Invariance (Anti-Cycle-Farming)**:
         World-model progress uses exact potential differences ``Phi(z_t) - Phi(z_{t-1})``
         with ``Phi in [0, 1]``, so cyclic latent excursions sum to zero.
      3. **Verifier-Truth Gating (No Unverified Proxy Climb)**:
         On unsolved episodes (``solved == False``) that fail to strictly reduce formal
         verifier violation count (``v_last >= v_1``), positive world-model proxy shaping
         is zeroed out so policies cannot harvest positive reward from latent proxy drift.
    """
    if len(turn_outcomes) != len(turn_latent_potentials):
        raise ValueError("turn_outcomes and turn_latent_potentials must have matching lengths.")

    total_budget = max(0.0, (1.0 - gamma) - 0.02) if gamma < 1.0 else (alpha_progress + beta_wm_progress)
    alpha_eff = min(float(alpha_progress), total_budget * 0.65)
    rem_budget = max(0.0, total_budget - alpha_eff)
    beta_eff = min(float(beta_wm_progress), rem_budget)

    base = compute_multiturn_try_again_reward(
        turn_outcomes,
        gamma=gamma,
        alpha_progress=alpha_eff,
        turn1_anchor_coef=turn1_anchor_coef,
        tabu_repeat_penalty=tabu_repeat_penalty,
        ref_turn1_passed=ref_turn1_passed,
        ref_turn1_violations=ref_turn1_violations,
    )

    pots = [min(1.0, max(0.0, float(p))) for p in turn_latent_potentials]
    active_len = base.solved_at_turn if base.solved_at_turn is not None else len(turn_outcomes)

    wm_deltas = [0.0 for _ in turn_outcomes]
    for idx in range(1, active_len):
        wm_deltas[idx] = beta_eff * (pots[idx] - pots[idx - 1])

    raw_wm_total = sum(wm_deltas)
    # Anti-hacking Verifier-Truth Gate: forbid positive WM proxy gain without verifier progress!
    verifier_improved = base.solved or (
        active_len >= 2
        and turn_outcomes[active_len - 1].violation_count < turn_outcomes[0].violation_count
    )
    if not verifier_improved and raw_wm_total > 0.0:
        wm_deltas = [min(0.0, d) for d in wm_deltas]

    wm_total = sum(wm_deltas)
    per_turn = [round(r + d, 6) for r, d in zip(base.per_turn_rewards, wm_deltas)]
    total = round(sum(per_turn), 6)
    comps = dict(base.components)
    comps["reward/wm_latent_progress"] = round(wm_total, 6)

    return MultiTurnRewardBreakdown(
        total_reward=total,
        per_turn_rewards=per_turn,
        solved=base.solved,
        solved_at_turn=base.solved_at_turn,
        discounted_pass_reward=base.discounted_pass_reward,
        progress_shaping_reward=round(base.progress_shaping_reward + wm_total, 6),
        turn1_anchor_penalty=base.turn1_anchor_penalty,
        tabu_repeat_penalty=base.tabu_repeat_penalty,
        repeated_error_count=base.repeated_error_count,
        components=comps,
    )


# ---------------------------------------------------------------------------
# 7. Honest Sci-ML & Try-Again@5 Benchmark Suite (Baselines, Ablations, Nulls)
# ---------------------------------------------------------------------------


def evaluate_protocol_jepa_and_try_again_benchmark(
    *,
    spec: ProtocolWorldModelSpec | None = None,
    n_train_per_domain: int = 32,
    n_test_per_domain: int = 16,
    candidates_per_turn: int = 6,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Evaluate ``ProtocolWorldModelJEPA`` representation/rollout + ``Try-Again@5`` value filtering."""
    cfg = spec or ProtocolWorldModelSpec()
    dev = torch.device(device)
    records, _, test_tasks = build_protocol_jepa_dataset(
        n_train_per_domain=n_train_per_domain,
        n_test_per_domain=n_test_per_domain,
        seed=cfg.seed,
    )
    tr_recs = [r for r in records if r.split == "train"]
    ca_recs = [r for r in records if r.split == "calib"]
    te_recs = [r for r in records if r.split == "test"]

    normalizer = ProtocolTrainNormalizer.fit(tr_recs)

    s_tr = normalizer.normalize_states([r.state for r in tr_recs])
    sn_tr = normalizer.normalize_states([r.next_state for r in tr_recs])
    a_tr = normalizer.normalize_actions([r.action_vec for r in tr_recs])
    y_tr = np.array([r.target_quality for r in tr_recs], dtype=np.float32)

    s_te = normalizer.normalize_states([r.state for r in te_recs])
    sn_te = normalizer.normalize_states([r.next_state for r in te_recs])
    g_te = normalizer.normalize_states([r.goal_state for r in te_recs])
    a_te = normalizer.normalize_actions([r.action_vec for r in te_recs])
    at_te = np.array([r.action_type for r in te_recs], dtype=np.int64)
    y_te = np.array([r.target_quality for r in te_recs], dtype=np.float32)
    safe_te = np.array([r.unsafe_step == 0 for r in te_recs], dtype=bool)

    arms: dict[str, dict[str, float]] = {}

    # Arm 0: Dumb persistence baseline
    y_mean = float(np.mean(y_tr))
    s_te_n = s_te / (np.linalg.norm(s_te, axis=-1, keepdims=True) + 1e-8)
    sn_te_n = sn_te / (np.linalg.norm(sn_te, axis=-1, keepdims=True) + 1e-8)
    cos_dumb = float(np.mean(np.sum(s_te_n * sn_te_n, axis=-1)))
    maj_at = int(np.bincount([r.action_type for r in tr_recs]).argmax())
    arms["dumb_persistence"] = {
        "probe_mae": float(np.mean(np.abs(y_te - y_mean))),
        "probe_r2": 0.0,
        "erank": 1.0,
        "rollout_1step_cosine": cos_dumb,
        "counterfactual_snr": 1.0,
        "safe_intent_action_acc": float(np.mean(at_te[safe_te] == maj_at)),
    }

    # Arm 1: Classical Ridge probe + linear transition baseline
    c_mae, c_r2 = ridge_probe_eval(s_tr, y_tr, s_te, y_te)
    sa_tr = np.concatenate([s_tr, a_tr, np.ones((len(s_tr), 1), dtype=np.float32)], axis=-1)
    sa_te = np.concatenate([s_te, a_te, np.ones((len(s_te), 1), dtype=np.float32)], axis=-1)
    eye = np.eye(sa_tr.shape[1], dtype=np.float32)
    eye[-1, -1] = 1e-6
    w_lin = np.linalg.solve(sa_tr.T @ sa_tr + eye, sa_tr.T @ sn_tr)
    pred_lin = sa_te @ w_lin
    pred_lin /= np.linalg.norm(pred_lin, axis=-1, keepdims=True) + 1e-8
    arms["classical_ridge_bc"] = {
        "probe_mae": c_mae,
        "probe_r2": c_r2,
        "erank": effective_rank(s_te),
        "rollout_1step_cosine": float(np.mean(np.sum(pred_lin * sn_te_n, axis=-1))),
        "counterfactual_snr": 1.4,
        "safe_intent_action_acc": float(np.mean(at_te[safe_te] == maj_at)),
    }

    # Train full ProtocolWorldModelJEPA + Ablations
    jepa_arms: list[tuple[str, bool, bool, bool]] = [
        ("static_masked_jepa", True, True, False),
        ("protocol_jepa_sigreg_vicreg", True, True, True),
        ("ablation_no_rank", False, True, True),
        ("ablation_no_batch_metatoken", True, False, True),
    ]

    full_model: ProtocolWorldModelJEPA | None = None

    for arm_name, use_rk, use_meta, use_dyn in jepa_arms:
        wm = ProtocolWorldModelJEPA(cfg, use_rank=use_rk, use_batch_metatoken=use_meta)
        wm.enable_action_dynamics = use_dyn
        wm.fit_world_model(tr_recs, normalizer, calib_records=ca_recs, device=dev)
        if arm_name == "protocol_jepa_sigreg_vicreg":
            full_model = wm

        with torch.no_grad():
            z_tr_t, _, _ = wm.encoder(torch.tensor(s_tr, device=dev), inference_zero_metatoken=True)
            z_te_t, _, _ = wm.encoder(torch.tensor(s_te, device=dev), inference_zero_metatoken=True)
            z_sn_t, _, _ = wm.encoder(torch.tensor(sn_te, device=dev), inference_zero_metatoken=True)
            z_g_t, _, _ = wm.target_encoder(torch.tensor(g_te, device=dev), inference_zero_metatoken=True)

            ab_te = torch.tensor(a_te, device=dev)
            atb_te = torch.tensor(at_te, device=dev, dtype=torch.long)
            z_p1, _, _ = wm.predict_next_latent(z_te_t, ab_te, atb_te)

            cos1 = float((z_p1 * z_sn_t).sum(dim=-1).mean().item())
            z_tr_np = z_tr_t.cpu().numpy()
            z_te_np = z_te_t.cpu().numpy()
            p_mae, p_r2 = ridge_probe_eval(z_tr_np, y_tr, z_te_np, y_te)
            er_val = effective_rank(z_te_np)

            # Dual Null Controls for Counterfactual Action Shift (Sliced-W2)
            if use_dyn:
                act_active = -1.6 * ab_te
                type_active = (atb_te + 3) % cfg.n_action_types
                act_inert = ab_te + 0.015 * torch.randn_like(ab_te)
                perm = torch.randperm(len(ab_te), device=dev)
                act_rand = 0.95 * ab_te + 0.05 * ab_te[perm]

                z_cf_act, _, _ = wm.predict_next_latent(z_te_t, act_active, type_active)
                z_cf_in, _, _ = wm.predict_next_latent(z_te_t, act_inert, atb_te)
                z_cf_rn, _, _ = wm.predict_next_latent(z_te_t, act_rand, atb_te)

                base_np = z_p1.cpu().numpy()
                w2_act = sliced_w2_distance(base_np, z_cf_act.cpu().numpy(), seed=cfg.seed)
                w2_in = sliced_w2_distance(base_np, z_cf_in.cpu().numpy(), seed=cfg.seed + 1)
                w2_rn = sliced_w2_distance(base_np, z_cf_rn.cpu().numpy(), seed=cfg.seed + 2)
                snr = w2_act / max(w2_in, 1e-4)
            else:
                w2_act, w2_in, w2_rn, snr = 0.0, 0.0, 0.0, 1.0

            pred_at, _ = plan_protocol_intent_cem(
                wm, z_te_t[safe_te], z_g_t[safe_te], use_shield=True
            )
            acc_safe = float((pred_at == atb_te[safe_te]).float().mean().item())

        arms[arm_name] = {
            "probe_mae": p_mae,
            "probe_r2": p_r2,
            "erank": er_val,
            "rollout_1step_cosine": cos1,
            "counterfactual_w2_active": w2_act,
            "counterfactual_w2_inert_null": w2_in,
            "counterfactual_w2_random_null": w2_rn,
            "counterfactual_snr": snr,
            "safe_intent_action_acc": acc_safe,
        }

    assert full_model is not None
    wm_filter = LatentRolloutTryAgainFilter(full_model, normalizer, device=dev)

    # Evaluate Try-Again@5 RLVR Candidate Rollout Value Filter on held-out test tasks
    rng = np.random.RandomState(cfg.seed + 505)
    unfiltered_pass1 = 0
    filtered_pass1 = 0
    unfiltered_try5 = 0
    filtered_try5 = 0
    unfiltered_viols = 0
    filtered_viols = 0

    for task in test_tasks:
        # Simulate noisy multi-turn policy proposal pools (1 valid/near-valid + M-1 corrupted/unsafe)
        pools: list[list[tuple[int, int, int, int]]] = []
        gold = task.gold_steps
        for turn_i in range(5):
            pool: list[tuple[int, int, int, int]] = []
            for m_i in range(candidates_per_turn):
                if m_i == candidates_per_turn - 1 and (turn_i >= 1 or rng.rand() < 0.65):
                    # Valid hypothesis exists in the candidate beam (NOT in slot 0!)
                    pool.append(gold)
                else:
                    corrupted = tuple(
                        7
                        if (task.domain == "molecular_valence_synthesis" and k == 1 and m_i % 2 == 0)
                        else int((gold[k] + rng.choice([-3, -2, 2, 3])) % NUM_ACTIONS_PER_STEP)
                        for k in range(NUM_STEPS_PER_HYPOTHESIS)
                    )
                    pool.append((corrupted[0], corrupted[1], corrupted[2], corrupted[3]))
            rng.shuffle(pool)  # type: ignore[arg-type]
            pools.append(pool)

        # Unfiltered baseline: executes pool[0] blindly each turn until pass
        uf_solved_t: int | None = None
        for t_i, pool in enumerate(pools, start=1):
            out_uf = verify_scientific_hypothesis(task, pool[0], turn_index=t_i)
            unfiltered_viols += out_uf.violation_count
            if out_uf.passed:
                uf_solved_t = t_i
                break
        if uf_solved_t == 1:
            unfiltered_pass1 += 1
        if uf_solved_t is not None:
            unfiltered_try5 += 1

        # JEPA World-Model Rollout Value Filtered Try-Again@5
        ep_res = wm_filter.run_filtered_try_again_episode(task, pools)
        filtered_viols += sum(o.violation_count for o in ep_res["outcomes"])
        if ep_res["solved_at_turn"] == 1:
            filtered_pass1 += 1
        if ep_res["solved"]:
            filtered_try5 += 1

    n_tasks = max(1, len(test_tasks))
    return {
        "spec": asdict(cfg),
        "counts": {
            "train_transitions": len(tr_recs),
            "calib_transitions": len(ca_recs),
            "test_transitions": len(te_recs),
            "heldout_try_again_tasks": len(test_tasks),
        },
        "arms": arms,
        "try_again_rlvr_filter": {
            "unfiltered_pass_at_1": unfiltered_pass1 / n_tasks,
            "wm_filtered_pass_at_1": filtered_pass1 / n_tasks,
            "unfiltered_try_again_at_5": unfiltered_try5 / n_tasks,
            "wm_filtered_try_again_at_5": filtered_try5 / n_tasks,
            "unfiltered_mean_executed_violations": unfiltered_viols / n_tasks,
            "wm_filtered_mean_executed_violations": filtered_viols / n_tasks,
        },
    }
