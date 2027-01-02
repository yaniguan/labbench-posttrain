"""Scaled Biological & Embodied World-Model Post-Training (`BioWorldJEPA v2`).

Executes two real-data, multi-seed, decision-relevant post-training benchmarks with ZERO
cross-split leakage (`SplitGuard` DOI-disjoint for CALiSol-23; episode-disjoint for
`lerobot/droid_100` and `lerobot/toto`):

1. **Experiment A — Real `CALiSol-23` (`13,228` measured rows, `27` DOIs) Active Decision World Model**:
   - Scales a PyTorch `EnsembleResidualWM` (`Rank + Value` dual features + LayerNorm + GELU +
     heteroscedastic variance head, `M=5` members) on VTF physical-chemistry features across
     `train` DOIs only.
   - Runs split-conformal calibration on `val` DOIs and evaluates distance-stratified OOD Spearman
     correlation, 90% empirical coverage, and selective risk-coverage AURC on `7` unseen `test` DOIs.
   - Runs full 3-stage post-training of a formulation-scoring decision policy:
       * Stage 1 (`SFT`): behavior cloning on top-quartile real conductivity records (train DOIs)
       * Stage 2 (`MPO`): offline DPO + BCO preference alignment on matched-T real improvement pairs
       * Stage 3 (`GDPO`): online multi-channel verifiable RLVR using `posttrain.advantages.gdpo_advantages`
         and frozen-SFT Schulman `k3` Reverse-KL (`posttrain.kl.kl_k3`)
   - Benchmarks 6-round closed-loop batch acquisition (`batch_size=8`, `48` wet-lab queries out of
     `1,898` unseen-DOI real measurements) with genuine between-round surrogate/policy refitting
     on newly acquired observations (plus static baselines for direct closed-loop vs static ablation).

2. **Experiment B — Real Embodied `v0/robot_frames.parquet` (`20,517` frames) Multi-Step Dynamics**:
   - Trains a 3-member PyTorch multi-step (`H=5`) residual world-model ensemble on `lerobot/droid_100`
     and `lerobot/toto` with a `10% / 25% / 50% / 100%` episode data-scaling curve, strictly
     episode-disjoint train / conformal-calibration / evaluation splits (carving held-out calibration
     episodes when a dataset lacks a `test` split), and per-fraction normalization fit only on each
     fraction's training episodes.
   - Evaluates `k = 1, 5, 10, 20`-step open-loop rollout MSE vs `copy_state` and `linear_ridge`,
     plus 90% split-conformal coverage and AURC under horizon drift.
"""

from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from bioenvs.calisol import TEST_DOIS, VAL_DOIS, load_clean_calisol_records
from bioenvs.calisol_surrogate import FeatureSpace, TrainAtlasIndex, log_k, vtf_features
from posttrain.advantages import gdpo_advantages
from posttrain.kl import reverse_kl_loss_term

REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class BioWorldV2Spec:
    """Immutable configuration for the scaled real-data BioWorld v2 benchmark."""

    calisol_ensemble_size: int = 5
    calisol_hidden_dim: int = 128
    calisol_wm_epochs: int = 35
    calisol_wm_batch_size: int = 256
    calisol_wm_lr: float = 2.0e-3
    policy_hidden_dim: int = 96
    sft_epochs: int = 25
    mpo_epochs: int = 20
    mpo_beta: float = 0.25
    gdpo_steps: int = 25
    gdpo_group_size: int = 8
    gdpo_kl_coef: float = 0.03
    conformal_alpha: float = 0.10
    active_rounds: int = 6
    active_batch_size: int = 8
    active_update_steps: int = 12
    active_update_lr: float = 5.0e-4
    robot_ensemble_size: int = 3
    robot_hidden_dim: int = 128
    robot_epochs: int = 16
    robot_train_horizon: int = 5
    robot_batch_size: int = 256
    robot_lr: float = 2.5e-3
    robot_scaling_fracs: tuple[float, ...] = (0.10, 0.25, 0.50, 1.00)
    seed: int = 0


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    rx = pd.Series(x).rank(method="average").to_numpy(dtype=np.float64, copy=True)
    ry = pd.Series(y).rank(method="average").to_numpy(dtype=np.float64, copy=True)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    return float(np.sum(rx * ry) / denom) if denom > 1e-12 else 0.0


def _aurc(abs_err: np.ndarray, unc: np.ndarray) -> float:
    order = np.argsort(unc)
    sorted_e = abs_err[order]
    cum = np.cumsum(sorted_e) / np.arange(1, len(sorted_e) + 1)
    return float(np.mean(cum))


def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    s_sorted = np.sort(np.asarray(scores, dtype=np.float64))
    n = len(s_sorted)
    if n == 0:
        return float("inf")
    rank = int(math.ceil((n + 1) * (1.0 - alpha)))
    if rank > n:
        return float("inf")
    return float(s_sorted[max(0, rank - 1)])


def _fit_ridge_cv(x_tr: np.ndarray, y_tr: np.ndarray) -> tuple[np.ndarray, float]:
    n, d = x_tr.shape
    xb = np.concatenate([x_tr, np.ones((n, 1), dtype=np.float64)], axis=1)
    split = max(16, int(0.8 * n))
    x_s, y_s = xb[:split], y_tr[:split]
    x_v, y_v = xb[split:], y_tr[split:]
    xtx = x_s.T @ x_s
    xty = x_s.T @ y_s
    best_reg, best_mse = 1.0, float("inf")
    for reg in (0.1, 1.0, 5.0, 20.0, 80.0):
        pen = np.eye(d + 1, dtype=np.float64) * reg
        pen[-1, -1] = 1e-6
        w = np.linalg.solve(xtx + pen, xty)
        mse = float(np.mean((x_v @ w - y_v) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_reg = reg
    pen_f = np.eye(d + 1, dtype=np.float64) * best_reg
    pen_f[-1, -1] = 1e-6
    return np.linalg.solve(xb.T @ xb + pen_f, xb.T @ y_tr).astype(np.float32), best_reg


def _predict_ridge(w: np.ndarray, x: np.ndarray) -> np.ndarray:
    xb = np.concatenate([x, np.ones((len(x), 1), dtype=np.float32)], axis=1)
    return xb @ w


def _refit_ridge_fixed_l2(x_tr: np.ndarray, y_tr: np.ndarray, l2_reg: float) -> np.ndarray:
    n, d = x_tr.shape
    xb = np.concatenate([x_tr.astype(np.float64), np.ones((n, 1), dtype=np.float64)], axis=1)
    pen = np.eye(d + 1, dtype=np.float64) * float(l2_reg)
    pen[-1, -1] = 1e-6
    return np.linalg.solve(xb.T @ xb + pen, xb.T @ y_tr.astype(np.float64)).astype(np.float32)


def _rank_value_augment(x: np.ndarray) -> np.ndarray:
    order = np.argsort(np.argsort(x, axis=1, kind="mergesort"), axis=1, kind="mergesort")
    ranks = order.astype(np.float32) / float(max(1, x.shape[1] - 1))
    return np.concatenate([x.astype(np.float32), ranks], axis=1)


# ---------------------------------------------------------------------------
# Experiment A: Real CALiSol-23 Scaled World Model & 3-Stage Post-Training
# ---------------------------------------------------------------------------


class _HeteroscedasticResMLP(nn.Module):
    """3-layer LayerNorm+GELU Residual MLP predicting `(mean_log_k, log_var)`."""

    def __init__(self, d_in: int, d_hidden: int) -> None:
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d_in, d_hidden), nn.LayerNorm(d_hidden), nn.GELU())
        self.b1 = nn.Sequential(nn.Linear(d_hidden, d_hidden), nn.LayerNorm(d_hidden), nn.GELU())
        self.b2 = nn.Sequential(nn.Linear(d_hidden, d_hidden), nn.LayerNorm(d_hidden), nn.GELU())
        self.head = nn.Linear(d_hidden, 2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.inp(x)
        h = h + 0.5 * self.b1(h)
        h = h + 0.5 * self.b2(h)
        out = self.head(h)
        mu = out[:, 0]
        log_var = torch.clamp(out[:, 1], -6.0, 3.0)
        return mu, log_var


class _PolicyScorerNet(nn.Module):
    """Contextual formulation preference scorer used for SFT -> MPO -> GDPO."""

    def __init__(self, d_in: int, d_hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_hidden // 2),
            nn.GELU(),
            nn.Linear(d_hidden // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _train_calisol_ensemble(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    *,
    n_members: int,
    d_hidden: int,
    epochs: int,
    batch_size: int,
    lr: float,
    alpha: float,
    seed: int,
    device: torch.device,
) -> tuple[list[_HeteroscedasticResMLP], float]:
    models: list[_HeteroscedasticResMLP] = []
    rng = np.random.default_rng(seed)
    n_tr = len(x_tr)
    y_mu = float(np.mean(y_tr))
    y_sd = float(max(np.std(y_tr), 1e-3))
    y_tr_norm = ((y_tr - y_mu) / y_sd).astype(np.float32)

    for m_i in range(n_members):
        _set_seed(seed + 101 * m_i)
        boot = rng.integers(0, n_tr, size=n_tr)
        ds = TensorDataset(
            torch.tensor(x_tr[boot], dtype=torch.float32),
            torch.tensor(y_tr_norm[boot], dtype=torch.float32),
        )
        dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)
        model = _HeteroscedasticResMLP(x_tr.shape[1], d_hidden).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        model.train()
        for _ in range(epochs):
            for xb, yb in dl:
                xb = xb.to(device)
                yb = yb.to(device)
                mu, log_var = model(xb)
                inv_var = torch.exp(-log_var)
                nll = 0.5 * (inv_var * (mu - yb).pow(2) + log_var).mean()
                mse = F.mse_loss(mu, yb)
                loss = 0.7 * mse + 0.3 * nll
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
        model.eval()
        models.append(model)

    mu_val, std_val = _predict_calisol_ensemble(models, x_val, y_mu=y_mu, y_sd=y_sd, device=device)
    scores = np.abs(y_val - mu_val) / np.maximum(std_val, 0.05)
    q_hat = _conformal_quantile(scores, alpha)
    return models, q_hat


@torch.no_grad()
def _predict_calisol_ensemble(
    models: list[_HeteroscedasticResMLP],
    x: np.ndarray,
    *,
    y_mu: float,
    y_sd: float,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    xt = torch.tensor(x, dtype=torch.float32, device=device)
    mus = []
    vars_ale = []
    for m in models:
        mu_n, lv = m(xt)
        mu = mu_n.cpu().numpy() * y_sd + y_mu
        var_a = np.exp(lv.cpu().numpy()) * (y_sd * y_sd)
        mus.append(mu)
        vars_ale.append(var_a)
    mu_mat = np.stack(mus, axis=0)
    var_mat = np.stack(vars_ale, axis=0)
    mean_pred = mu_mat.mean(axis=0).astype(np.float64)
    total_var = mu_mat.var(axis=0) + var_mat.mean(axis=0)
    return mean_pred, np.sqrt(np.maximum(total_var, 1e-6)).astype(np.float64)


def _online_update_calisol_ensemble(
    models: list[_HeteroscedasticResMLP],
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_acq: np.ndarray,
    y_acq: np.ndarray,
    *,
    y_mu: float,
    y_sd: float,
    steps: int,
    lr: float,
    seed: int,
    device: torch.device,
) -> None:
    """Refit each cloned ensemble member on newly acquired labels plus train replay."""
    if len(x_acq) == 0 or steps <= 0:
        return
    rng = np.random.default_rng(seed)
    y_tr_n = ((y_tr - y_mu) / y_sd).astype(np.float32)
    y_acq_n = ((y_acq - y_mu) / y_sd).astype(np.float32)
    n_tr = len(x_tr)
    n_acq = len(x_acq)
    replay_bs = min(128, n_tr)

    for m_i, model in enumerate(models):
        _set_seed(seed + 37 * m_i)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-4)
        model.train()
        for _ in range(steps):
            acq_idx = rng.integers(0, n_acq, size=n_acq)
            rep_idx = rng.integers(0, n_tr, size=replay_bs)
            xa = torch.tensor(x_acq[acq_idx], dtype=torch.float32, device=device)
            ya = torch.tensor(y_acq_n[acq_idx], dtype=torch.float32, device=device)
            xr = torch.tensor(x_tr[rep_idx], dtype=torch.float32, device=device)
            yr = torch.tensor(y_tr_n[rep_idx], dtype=torch.float32, device=device)

            mu_a, lv_a = model(xa)
            nll_a = 0.5 * (torch.exp(-lv_a) * (mu_a - ya).pow(2) + lv_a).mean()
            loss_a = 0.7 * F.mse_loss(mu_a, ya) + 0.3 * nll_a

            mu_r, lv_r = model(xr)
            nll_r = 0.5 * (torch.exp(-lv_r) * (mu_r - yr).pow(2) + lv_r).mean()
            loss_r = 0.7 * F.mse_loss(mu_r, yr) + 0.3 * nll_r

            loss = 0.25 * loss_a + 0.75 * loss_r
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        model.eval()


def _online_update_policy_scorer(
    net: _PolicyScorerNet,
    x_tr: np.ndarray,
    y_tr_k: np.ndarray,
    x_acq: np.ndarray,
    y_acq_k: np.ndarray,
    *,
    y_k_mu: float,
    y_k_sd: float,
    steps: int,
    lr: float,
    seed: int,
    device: torch.device,
    ref_net: _PolicyScorerNet | None = None,
    mpo_beta: float = 0.25,
) -> None:
    """Refit a cloned policy scorer on newly acquired wet-lab outcomes plus train replay.

    When `ref_net` is `None` (Stage 1 SFT scorer), updates via replay-balanced regression onto
    normalized measured conductivity. When `ref_net` is provided (Stage 2+3 MPO/GDPO preference
    policy), updates via reference-anchored online DPO preference margins over `(acquired, replay)`
    and within-acquired outcome pairs so the learned preference logit scale is preserved.
    """
    if len(x_acq) == 0 or steps <= 0:
        return
    rng = np.random.default_rng(seed)
    _set_seed(seed)
    n_tr = len(x_tr)
    n_acq = len(x_acq)
    replay_bs = min(128, n_tr)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=2e-4)
    net.train()

    if ref_net is None:
        y_tr_tgt = ((y_tr_k - y_k_mu) / y_k_sd).astype(np.float32)
        y_acq_tgt = ((y_acq_k - y_k_mu) / y_k_sd).astype(np.float32)
        for _ in range(steps):
            rep_idx = rng.integers(0, n_tr, size=replay_bs)
            xa = torch.tensor(x_acq, dtype=torch.float32, device=device)
            ya = torch.tensor(y_acq_tgt, dtype=torch.float32, device=device)
            xr = torch.tensor(x_tr[rep_idx], dtype=torch.float32, device=device)
            yr = torch.tensor(y_tr_tgt[rep_idx], dtype=torch.float32, device=device)
            loss = 0.25 * F.mse_loss(net(xa), ya) + 0.75 * F.mse_loss(net(xr), yr)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
    else:
        for _ in range(steps):
            rep_idx = rng.integers(0, n_tr, size=replay_bs)
            xa = torch.tensor(x_acq, dtype=torch.float32, device=device)
            xr = torch.tensor(x_tr[rep_idx], dtype=torch.float32, device=device)
            y_rep_k = y_tr_k[rep_idx]
            with torch.no_grad():
                ra = ref_net(xa)
                rr = ref_net(xr)
            sa = net(xa)
            sr = net(xr)

            # Anchor policy scores on the train manifold to prevent drift/forgetting
            loss_anchor = F.mse_loss(sr, rr)

            # Online DPO preference margins comparing acquired wet-lab outcomes vs train replay
            n_cmp = min(64, n_acq * 4)
            ai = rng.integers(0, n_acq, size=n_cmp)
            ri = rng.integers(0, replay_bs, size=n_cmp)
            diff_k = y_acq_k[ai] - y_rep_k[ri]
            valid = np.abs(diff_k) > 0.5
            loss_pref = torch.tensor(0.0, device=device)
            if np.any(valid):
                ai_v = ai[valid]
                ri_v = ri[valid]
                sign_v = torch.tensor(np.where(diff_k[valid] > 0.0, 1.0, -1.0), dtype=torch.float32, device=device)
                margin = mpo_beta * sign_v * ((sa[ai_v] - ra[ai_v]) - (sr[ri_v] - rr[ri_v]))
                loss_pref = -F.logsigmoid(margin).mean()

            # Within-acquired pairwise preference ranking when >= 4 measurements exist
            if n_acq >= 4:
                med = float(np.median(y_acq_k))
                hi = np.where(y_acq_k > med)[0]
                lo = np.where(y_acq_k <= med)[0]
                if len(hi) > 0 and len(lo) > 0:
                    n_p = min(24, len(hi) * len(lo))
                    wi = rng.choice(hi, size=n_p, replace=True)
                    li = rng.choice(lo, size=n_p, replace=True)
                    in_margin = mpo_beta * ((sa[wi] - ra[wi]) - (sa[li] - ra[li]))
                    loss_pref = loss_pref + 0.5 * (-F.logsigmoid(in_margin).mean())

            loss = 0.65 * loss_pref + 0.35 * loss_anchor
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
    net.eval()


def _train_decision_policy_sft_mpo_gdpo(
    x_tr: np.ndarray,
    y_tr_k: np.ndarray,
    temps_tr: np.ndarray,
    dists_tr: np.ndarray,
    mu_tr: np.ndarray,
    std_tr: np.ndarray,
    spec: BioWorldV2Spec,
    *,
    seed: int,
    device: torch.device,
) -> tuple[_PolicyScorerNet, _PolicyScorerNet, list[dict[str, float]]]:
    """Post-train a formulation scorer via SFT -> Offline MPO -> k3-anchored Online GDPO."""
    _set_seed(seed + 404)
    d_in = x_tr.shape[1]
    sft_net = _PolicyScorerNet(d_in, spec.policy_hidden_dim).to(device)
    opt_sft = torch.optim.AdamW(sft_net.parameters(), lr=3e-3, weight_decay=2e-4)

    # Stage 1: SFT regression/ranking onto normalized real measured conductivity (top-quartile emphasis)
    y_rank = pd.Series(y_tr_k).rank(pct=True).to_numpy(dtype=np.float32)
    w_sft = np.where(y_rank >= 0.75, 2.5, 1.0).astype(np.float32)
    y_tgt = ((y_tr_k - float(y_tr_k.mean())) / max(float(y_tr_k.std()), 1e-3)).astype(np.float32)
    ds_sft = TensorDataset(
        torch.tensor(x_tr, dtype=torch.float32),
        torch.tensor(y_tgt, dtype=torch.float32),
        torch.tensor(w_sft, dtype=torch.float32),
    )
    dl_sft = DataLoader(ds_sft, batch_size=256, shuffle=True)
    sft_net.train()
    for _ in range(spec.sft_epochs):
        for xb, yb, wb in dl_sft:
            xb, yb, wb = xb.to(device), yb.to(device), wb.to(device)
            pred = sft_net(xb)
            loss = (wb * (pred - yb).pow(2)).mean()
            opt_sft.zero_grad()
            loss.backward()
            opt_sft.step()
    sft_net.eval()

    # Freeze SFT checkpoint as reference policy for MPO & GDPO k3 Reverse-KL anchor
    ref_net = _PolicyScorerNet(d_in, spec.policy_hidden_dim).to(device)
    ref_net.load_state_dict(sft_net.state_dict())
    for p in ref_net.parameters():
        p.requires_grad = False
    ref_net.eval()

    pol_net = _PolicyScorerNet(d_in, spec.policy_hidden_dim).to(device)
    pol_net.load_state_dict(sft_net.state_dict())

    # Stage 2: Offline MPO (DPO pairwise margin + BCO binary anchor + small SFT mix)
    rng = np.random.default_rng(seed + 505)
    pair_w, pair_l = [], []
    temp_bins = np.round(temps_tr / 10.0).astype(np.int64)
    for tb in np.unique(temp_bins):
        idxs = np.where(temp_bins == tb)[0]
        if len(idxs) < 12:
            continue
        ys = y_tr_k[idxs]
        hi_pool = idxs[ys >= np.percentile(ys, 70)]
        lo_pool = idxs[ys <= np.percentile(ys, 35)]
        if len(hi_pool) == 0 or len(lo_pool) == 0:
            continue
        n_pairs = min(400, len(hi_pool) * 2)
        wi = rng.choice(hi_pool, size=n_pairs, replace=True)
        li = rng.choice(lo_pool, size=n_pairs, replace=True)
        pair_w.extend(wi.tolist())
        pair_l.extend(li.tolist())

    if pair_w:
        pw_arr = np.asarray(pair_w, dtype=np.int64)
        pl_arr = np.asarray(pair_l, dtype=np.int64)
        opt_mpo = torch.optim.AdamW(pol_net.parameters(), lr=1.5e-3, weight_decay=2e-4)
        pol_net.train()
        n_p = len(pw_arr)
        for _ in range(spec.mpo_epochs):
            perm = rng.permutation(n_p)
            for st in range(0, n_p, 256):
                b_idx = perm[st : st + 256]
                xw = torch.tensor(x_tr[pw_arr[b_idx]], dtype=torch.float32, device=device)
                xl = torch.tensor(x_tr[pl_arr[b_idx]], dtype=torch.float32, device=device)
                yw = torch.tensor(y_tgt[pw_arr[b_idx]], dtype=torch.float32, device=device)
                with torch.no_grad():
                    rw = ref_net(xw)
                    rl = ref_net(xl)
                sw = pol_net(xw)
                sl = pol_net(xl)
                margin = spec.mpo_beta * ((sw - rw) - (sl - rl))
                loss_dpo = -F.logsigmoid(margin).mean()
                loss_bco = 0.5 * (F.binary_cross_entropy_with_logits(sw - rw, torch.ones_like(sw)) + F.binary_cross_entropy_with_logits(sl - rl, torch.zeros_like(sl)))
                loss_sft = F.mse_loss(sw, yw)
                loss = 0.65 * loss_dpo + 0.20 * loss_bco + 0.15 * loss_sft
                opt_mpo.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(pol_net.parameters(), 2.0)
                opt_mpo.step()

    # Stage 3: Online Multi-Reward GDPO over train-DOI formulation groups (frozen SFT k3 KL anchor)
    opt_gdpo = torch.optim.AdamW(pol_net.parameters(), lr=1.0e-3, weight_decay=1e-4)
    n_tr = len(x_tr)
    g_sz = spec.gdpo_group_size
    n_groups = 32
    lcb_tr = mu_tr - 0.75 * std_tr
    lcb_norm = ((lcb_tr - float(lcb_tr.mean())) / max(float(lcb_tr.std()), 1e-3)).astype(np.float32)
    nov_reward = np.clip(dists_tr / 0.5, 0.0, 1.0).astype(np.float32) * (y_tr_k > float(np.median(y_tr_k))).astype(np.float32)
    safe_reward = np.where(std_tr <= np.percentile(std_tr, 85), 1.0, 0.0).astype(np.float32)
    telemetry: list[dict[str, float]] = []

    pol_net.train()
    for step in range(spec.gdpo_steps):
        cand_idx = rng.integers(0, n_tr, size=(n_groups, g_sz))
        flat_idx = cand_idx.reshape(-1)
        xb = torch.tensor(x_tr[flat_idx], dtype=torch.float32, device=device)
        scores_flat = pol_net(xb)
        with torch.no_grad():
            ref_scores_flat = ref_net(xb)

        scores_g = scores_flat.reshape(n_groups, g_sz)
        ref_g = ref_scores_flat.reshape(n_groups, g_sz)
        logp_g = F.log_softmax(scores_g, dim=1)
        logp_ref_g = F.log_softmax(ref_g, dim=1)
        probs_g = logp_g.exp()

        group_ids = torch.arange(n_groups, device=device).repeat_interleave(g_sz)
        r_lcb = torch.tensor(lcb_norm[flat_idx], dtype=torch.float32, device=device)
        r_nov = torch.tensor(nov_reward[flat_idx], dtype=torch.float32, device=device)
        r_saf = torch.tensor(safe_reward[flat_idx], dtype=torch.float32, device=device)
        adv = gdpo_advantages(
            {"reward/wm_lcb": r_lcb, "reward/novelty": r_nov, "reward/trust_safe": r_saf},
            group_ids=group_ids,
            weights={"reward/wm_lcb": 0.55, "reward/novelty": 0.20, "reward/trust_safe": 0.25},
        ).detach()

        pg_loss = -(probs_g * adv.reshape(n_groups, g_sz)).sum(dim=1).mean()
        # Use repo's Schulman k3 Reverse-KL surrogate so both value AND gradient match KL(pi || pi_ref)
        kl_val = (
            probs_g.detach()
            * reverse_kl_loss_term(
                logp_g,
                logp_ref_g,
                estimator="k3",
                input_clamp_value=None,
                output_clamp_value=None,
            )
        ).sum(dim=1).mean()
        loss = pg_loss + spec.gdpo_kl_coef * kl_val
        opt_gdpo.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pol_net.parameters(), 2.0)
        opt_gdpo.step()

        if step in (0, spec.gdpo_steps // 2, spec.gdpo_steps - 1):
            telemetry.append(
                {
                    "step": float(step),
                    "mean_lcb_reward": round(float((probs_g.detach() * r_lcb.reshape(n_groups, g_sz)).sum(dim=1).mean().item()), 4),
                    "mean_novelty_reward": round(float((probs_g.detach() * r_nov.reshape(n_groups, g_sz)).sum(dim=1).mean().item()), 4),
                    "kl_k3_to_sft": round(float(kl_val.item()), 6),
                }
            )

    pol_net.eval()
    return sft_net, pol_net, telemetry


def run_calisol_active_decision_benchmark(
    *,
    seeds: tuple[int, ...] = (0, 1, 2),
    spec: BioWorldV2Spec | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Run Experiment A on real CALiSol-23 (13,228 rows, zero DOI overlap)."""
    cfg = spec or BioWorldV2Spec()
    dev = torch.device(device)
    records = load_clean_calisol_records()

    # Deterministic DOI-disjoint partition (matches bioenvs.calisol)
    tr_recs = [r for r in records if r["doi"] not in VAL_DOIS and r["doi"] not in TEST_DOIS]
    va_recs = [r for r in records if r["doi"] in VAL_DOIS]
    te_recs = [r for r in records if r["doi"] in TEST_DOIS]

    tr_dois = {r["doi"] for r in tr_recs}
    va_dois = {r["doi"] for r in va_recs}
    te_dois = {r["doi"] for r in te_recs}
    assert tr_dois.isdisjoint(va_dois) and tr_dois.isdisjoint(te_dois) and va_dois.isdisjoint(te_dois)

    space = FeatureSpace.from_records(tr_recs)
    x_tr_raw = vtf_features(tr_recs, space)
    x_va_raw = vtf_features(va_recs, space)
    x_te_raw = vtf_features(te_recs, space)

    # Fit-only-on-train z-score scaling
    mu_x = x_tr_raw.mean(axis=0)
    sd_x = np.maximum(x_tr_raw.std(axis=0), 1e-4)
    x_tr_z = ((x_tr_raw - mu_x) / sd_x).astype(np.float32)
    x_va_z = ((x_va_raw - mu_x) / sd_x).astype(np.float32)
    x_te_z = ((x_te_raw - mu_x) / sd_x).astype(np.float32)

    x_tr_aug = _rank_value_augment(x_tr_z)
    x_va_aug = _rank_value_augment(x_va_z)
    x_te_aug = _rank_value_augment(x_te_z)

    y_tr_log = log_k(tr_recs)
    y_va_log = log_k(va_recs)
    y_te_log = log_k(te_recs)
    y_tr_k = np.asarray([float(r["k_mS_cm"]) for r in tr_recs], dtype=np.float64)
    y_te_k = np.asarray([float(r["k_mS_cm"]) for r in te_recs], dtype=np.float64)
    t_tr = np.asarray([float(r["T_K"]) for r in tr_recs], dtype=np.float64)

    atlas_index = TrainAtlasIndex(train_records=tr_recs, atlas_records=tr_recs)
    # Leave-self-out DOI-level density proxy for train novelty shaping (avoids trivial self-distance=0)
    t_raw_dmat_sq = np.sum(x_tr_z * x_tr_z, axis=1, keepdims=True)
    # Sample 512 train anchors for fast O(N*512) novelty density estimate on CPU
    rng_nov = np.random.default_rng(0)
    anc_idx = rng_nov.choice(len(x_tr_z), size=min(512, len(x_tr_z)), replace=False)
    anc_mat = x_tr_z[anc_idx]
    sq_d = np.maximum(0.0, t_raw_dmat_sq + np.sum(anc_mat * anc_mat, axis=1)[None, :] - 2.0 * (x_tr_z @ anc_mat.T))
    # Mask self-matches (near 0) to pick nearest distinct neighbor
    sq_d_masked = np.where(sq_d < 1e-8, np.inf, sq_d)
    dists_tr = np.sqrt(np.min(sq_d_masked, axis=1)) / max(1.0, math.sqrt(float(x_tr_z.shape[1])))
    dists_te = np.asarray(
        [atlas_index.nearest_distance(r["salt"], r["c"], r["solvents"], r["T_K"]) for r in te_recs],
        dtype=np.float64,
    )
    top10_thr = float(np.percentile(y_te_k, 90))
    oracle_top_sorted = np.sort(y_te_k)[::-1]
    n_total_q = cfg.active_rounds * cfg.active_batch_size
    oracle_top_mean = float(np.mean(oracle_top_sorted[:n_total_q]))

    # Train-only CV Ridge baseline
    w_ridge, ridge_l2 = _fit_ridge_cv(x_tr_z.astype(np.float64), y_tr_log)
    pred_ridge_te = _predict_ridge(w_ridge, x_te_z).astype(np.float64)
    ridge_sp_all = _spearman_corr(pred_ridge_te, y_te_log)

    # Best-constant-train anchor distance ranking
    best_tr_idx = int(np.argmax(y_tr_k))
    best_tr_vec = x_tr_z[best_tr_idx]
    dist_to_best_tr = np.linalg.norm(x_te_z - best_tr_vec[None, :], axis=1)

    csv_path = REPO_ROOT / "data" / "calisol" / "calisol23.csv"
    data_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest() if csv_path.is_file() else ""

    per_seed = []
    for s in seeds:
        y_mu = float(y_tr_log.mean())
        y_sd = float(max(y_tr_log.std(), 1e-3))

        # Full Rank+Value ensemble world model
        wm_models, q_hat = _train_calisol_ensemble(
            x_tr_aug, y_tr_log, x_va_aug, y_va_log,
            n_members=cfg.calisol_ensemble_size,
            d_hidden=cfg.calisol_hidden_dim,
            epochs=cfg.calisol_wm_epochs,
            batch_size=cfg.calisol_wm_batch_size,
            lr=cfg.calisol_wm_lr,
            alpha=cfg.conformal_alpha,
            seed=s,
            device=dev,
        )
        # Ablation: no rank encoding (value-only) with identical ensemble size & bootstrap seed
        wm_norank, _ = _train_calisol_ensemble(
            x_tr_z, y_tr_log, x_va_z, y_va_log,
            n_members=cfg.calisol_ensemble_size,
            d_hidden=cfg.calisol_hidden_dim,
            epochs=cfg.calisol_wm_epochs,
            batch_size=cfg.calisol_wm_batch_size,
            lr=cfg.calisol_wm_lr,
            alpha=cfg.conformal_alpha,
            seed=s,
            device=dev,
        )

        mu_tr, std_tr = _predict_calisol_ensemble(wm_models, x_tr_aug, y_mu=y_mu, y_sd=y_sd, device=dev)
        mu_te, std_te = _predict_calisol_ensemble(wm_models, x_te_aug, y_mu=y_mu, y_sd=y_sd, device=dev)
        mu_te_nr, std_te_nr = _predict_calisol_ensemble(wm_norank, x_te_z, y_mu=y_mu, y_sd=y_sd, device=dev)

        # Conformal & distance-stratified OOD metrics on unseen DOIs
        radii = q_hat * np.maximum(std_te, 0.05)
        cov_90 = float(np.mean(np.abs(y_te_log - mu_te) <= radii))
        far_mask = dists_te >= 0.4
        near_mask = dists_te < 0.4
        wm_sp_all = _spearman_corr(mu_te, y_te_log)
        wm_sp_far = _spearman_corr(mu_te[far_mask], y_te_log[far_mask])
        wm_sp_near = _spearman_corr(mu_te[near_mask], y_te_log[near_mask])
        nr_sp_all = _spearman_corr(mu_te_nr, y_te_log)
        aurc_full = _aurc(np.abs(y_te_log - mu_te), std_te)
        aurc_nr = _aurc(np.abs(y_te_log - mu_te_nr), std_te_nr)

        # 3-stage post-training of formulation scorer (train DOIs ONLY!)
        sft_net, pol_net, gdpo_tel = _train_decision_policy_sft_mpo_gdpo(
            x_tr_aug, y_tr_k, t_tr, dists_tr, mu_tr, std_tr, cfg, seed=s, device=dev
        )
        with torch.no_grad():
            xt_te = torch.tensor(x_te_aug, dtype=torch.float32, device=dev)
            sft_score_te = sft_net(xt_te).cpu().numpy().astype(np.float64)
            pol_score_te = pol_net(xt_te).cpu().numpy().astype(np.float64)

        # Normalize score channels for clean closed-loop EVOI combination
        pol_z = (pol_score_te - pol_score_te.mean()) / max(pol_score_te.std(), 1e-6)
        sft_z = (sft_score_te - sft_score_te.mean()) / max(sft_score_te.std(), 1e-6)
        y_k_mu = float(y_tr_k.mean())
        y_k_sd = float(max(y_tr_k.std(), 1e-3))

        # 6-round closed-loop batch acquisition on unseen test DOIs:
        # adaptive strategies genuinely refit/update their surrogate or policy on newly acquired
        # labels after every round, while static baselines (`best_constant_train`,
        # `wm_static_conformal_lcb`) hold round-0 scores fixed for direct ablation.
        initial_scores: dict[str, np.ndarray | None] = {
            "random_acquisition": None,
            "best_constant_train": -dist_to_best_tr,
            "classical_ridge_greedy": pred_ridge_te,
            "wm_greedy_point_estimate": mu_te,
            "wm_pure_uncertainty_explore": std_te,
            "wm_static_conformal_lcb": mu_te - 1.0 * std_te,
            "wm_closed_loop_lcb": mu_te - 1.0 * std_te,
            "wm_evoi_conformal": mu_te + 0.35 * std_te,
            "bioworld_sft_policy": sft_z,
            "bioworld_sft_mpo_gdpo_policy": 0.55 * (mu_te - 0.5 * std_te) + 0.45 * pol_z,
        }
        adaptive_wm_strats = {
            "wm_greedy_point_estimate",
            "wm_pure_uncertainty_explore",
            "wm_closed_loop_lcb",
            "wm_evoi_conformal",
        }
        adaptive_strats = adaptive_wm_strats | {
            "classical_ridge_greedy",
            "bioworld_sft_policy",
            "bioworld_sft_mpo_gdpo_policy",
        }

        acq_results: dict[str, dict[str, Any]] = {}
        for st_idx, (name, init_score) in enumerate(initial_scores.items()):
            rng_a = np.random.default_rng(s + 909)
            picked: list[int] = []
            picked_set: set[int] = set()
            curve_mean_k: list[float] = []
            curve_batch_mean_k: list[float] = []
            round_score_shifts: list[float] = []

            cur_score = None if init_score is None else init_score.copy()
            static_topq: list[int] | None = (
                None
                if init_score is None
                else sorted(range(len(te_recs)), key=lambda idx: float(init_score[idx]), reverse=True)[:n_total_q]
            )

            cur_wm = copy.deepcopy(wm_models) if (name in adaptive_wm_strats or name == "bioworld_sft_mpo_gdpo_policy") else None
            cur_sft = copy.deepcopy(sft_net) if name == "bioworld_sft_policy" else None
            cur_pol = copy.deepcopy(pol_net) if name == "bioworld_sft_mpo_gdpo_policy" else None
            n_updates = 0

            for r_i in range(cfg.active_rounds):
                avail = [i for i in range(len(te_recs)) if i not in picked_set]
                if cur_score is None:
                    batch = rng_a.choice(avail, size=cfg.active_batch_size, replace=False).tolist()
                else:
                    order = sorted(avail, key=lambda idx: float(cur_score[idx]), reverse=True)
                    batch = order[: cfg.active_batch_size]
                picked.extend(batch)
                picked_set.update(batch)
                curve_mean_k.append(round(float(np.mean(y_te_k[picked])), 4))
                curve_batch_mean_k.append(round(float(np.mean(y_te_k[batch])), 4))

                if r_i + 1 < cfg.active_rounds and name in adaptive_strats:
                    prev_score = cur_score.copy()
                    upd_seed = s * 10000 + st_idx * 100 + r_i + 1
                    if name == "classical_ridge_greedy":
                        x_comb = np.concatenate([x_tr_z, x_te_z[picked]], axis=0)
                        y_comb = np.concatenate([y_tr_log, y_te_log[picked]], axis=0)
                        w_cur = _refit_ridge_fixed_l2(x_comb, y_comb, ridge_l2)
                        cur_score = _predict_ridge(w_cur, x_te_z).astype(np.float64)
                    elif name in adaptive_wm_strats:
                        assert cur_wm is not None
                        _online_update_calisol_ensemble(
                            cur_wm,
                            x_tr_aug,
                            y_tr_log,
                            x_te_aug[picked],
                            y_te_log[picked],
                            y_mu=y_mu,
                            y_sd=y_sd,
                            steps=cfg.active_update_steps,
                            lr=cfg.active_update_lr,
                            seed=upd_seed,
                            device=dev,
                        )
                        mu_cur, std_cur = _predict_calisol_ensemble(cur_wm, x_te_aug, y_mu=y_mu, y_sd=y_sd, device=dev)
                        if name == "wm_greedy_point_estimate":
                            cur_score = mu_cur
                        elif name == "wm_pure_uncertainty_explore":
                            cur_score = std_cur
                        elif name == "wm_closed_loop_lcb":
                            cur_score = mu_cur - 1.0 * std_cur
                        else:
                            cur_score = mu_cur + 0.35 * std_cur
                    elif name == "bioworld_sft_policy":
                        assert cur_sft is not None
                        _online_update_policy_scorer(
                            cur_sft,
                            x_tr_aug,
                            y_tr_k,
                            x_te_aug[picked],
                            y_te_k[picked],
                            y_k_mu=y_k_mu,
                            y_k_sd=y_k_sd,
                            steps=cfg.active_update_steps,
                            lr=cfg.active_update_lr,
                            seed=upd_seed,
                            device=dev,
                            ref_net=None,
                        )
                        with torch.no_grad():
                            s_cur = cur_sft(xt_te).cpu().numpy().astype(np.float64)
                        cur_score = (s_cur - s_cur.mean()) / max(s_cur.std(), 1e-6)
                    elif name == "bioworld_sft_mpo_gdpo_policy":
                        assert cur_wm is not None and cur_pol is not None
                        _online_update_calisol_ensemble(
                            cur_wm,
                            x_tr_aug,
                            y_tr_log,
                            x_te_aug[picked],
                            y_te_log[picked],
                            y_mu=y_mu,
                            y_sd=y_sd,
                            steps=cfg.active_update_steps,
                            lr=cfg.active_update_lr,
                            seed=upd_seed,
                            device=dev,
                        )
                        _online_update_policy_scorer(
                            cur_pol,
                            x_tr_aug,
                            y_tr_k,
                            x_te_aug[picked],
                            y_te_k[picked],
                            y_k_mu=y_k_mu,
                            y_k_sd=y_k_sd,
                            steps=cfg.active_update_steps,
                            lr=cfg.active_update_lr,
                            seed=upd_seed + 50,
                            device=dev,
                            ref_net=pol_net,
                            mpo_beta=cfg.mpo_beta,
                        )
                        mu_cur, std_cur = _predict_calisol_ensemble(cur_wm, x_te_aug, y_mu=y_mu, y_sd=y_sd, device=dev)
                        with torch.no_grad():
                            p_cur = cur_pol(xt_te).cpu().numpy().astype(np.float64)
                        p_z_cur = (p_cur - p_cur.mean()) / max(p_cur.std(), 1e-6)
                        cur_score = 0.55 * (mu_cur - 0.5 * std_cur) + 0.45 * p_z_cur
                    n_updates += 1
                    rem = [i for i in range(len(te_recs)) if i not in picked_set]
                    if rem:
                        round_score_shifts.append(float(np.mean(np.abs(cur_score[rem] - prev_score[rem]))))

            pk_k = y_te_k[picked]
            acq_results[name] = {
                "closed_loop_updates": name in adaptive_strats,
                "n_surrogate_updates": n_updates,
                "mean_pool_score_shift": round(float(np.mean(round_score_shifts)) if round_score_shifts else 0.0, 6),
                "differs_from_static_topq": False if static_topq is None else (set(picked) != set(static_topq)),
                "mean_measured_k_mS_cm": round(float(np.mean(pk_k)), 4),
                "max_discovered_k_mS_cm": round(float(np.max(pk_k)), 4),
                "top10pct_hit_rate": round(float(np.mean(pk_k >= top10_thr)), 4),
                "simple_regret_vs_oracle_topq_mS_cm": round(float(oracle_top_mean - np.mean(pk_k)), 4),
                "mean_novelty_dist_to_train": round(float(np.mean(dists_te[picked])), 4),
                "round_mean_k_curve": curve_mean_k,
                "round_batch_mean_k_curve": curve_batch_mean_k,
            }

        per_seed.append(
            {
                "seed": s,
                "wm_metrics": {
                    "ridge_selected_l2": ridge_l2,
                    "ridge_spearman_all": round(ridge_sp_all, 4),
                    "wm_full_spearman_all": round(wm_sp_all, 4),
                    "wm_full_spearman_near": round(wm_sp_near, 4),
                    "wm_full_spearman_far_ood": round(wm_sp_far, 4),
                    "wm_norank_spearman_all": round(nr_sp_all, 4),
                    "conformal_90_coverage": round(cov_90, 4),
                    "conformal_q_hat": round(q_hat, 4),
                    "selective_aurc_full": round(aurc_full, 4),
                    "selective_aurc_norank": round(aurc_nr, 4),
                    "wm_full_ensemble_size": len(wm_models),
                    "wm_norank_ensemble_size": len(wm_norank),
                    "total_ensemble_params": sum(p.numel() for m in wm_models for p in m.parameters()),
                    "norank_ensemble_params": sum(p.numel() for m in wm_norank for p in m.parameters()),
                },
                "gdpo_telemetry": gdpo_tel,
                "acquisition_strategies": acq_results,
            }
        )

    wm_keys = tuple(per_seed[0]["wm_metrics"].keys())
    agg_wm = {
        k: {
            "mean": round(float(np.mean([float(r["wm_metrics"][k]) for r in per_seed])), 4),
            "std": round(float(np.std([float(r["wm_metrics"][k]) for r in per_seed])), 4),
        }
        for k in wm_keys
    }
    strat_names = tuple(per_seed[0]["acquisition_strategies"].keys())
    m_keys = (
        "mean_measured_k_mS_cm",
        "max_discovered_k_mS_cm",
        "top10pct_hit_rate",
        "simple_regret_vs_oracle_topq_mS_cm",
        "mean_novelty_dist_to_train",
        "mean_pool_score_shift",
    )
    agg_acq = {
        st: {
            "closed_loop_updates": bool(per_seed[0]["acquisition_strategies"][st]["closed_loop_updates"]),
            "n_surrogate_updates": int(per_seed[0]["acquisition_strategies"][st]["n_surrogate_updates"]),
            "differs_from_static_topq_any_seed": any(
                bool(r["acquisition_strategies"][st]["differs_from_static_topq"]) for r in per_seed
            ),
            **{
                mk: {
                    "mean": round(float(np.mean([float(r["acquisition_strategies"][st][mk]) for r in per_seed])), 4),
                    "std": round(float(np.std([float(r["acquisition_strategies"][st][mk]) for r in per_seed])), 4),
                }
                for mk in m_keys
            },
        }
        for st in strat_names
    }

    return {
        "experiment": "calisol23_real_active_decision_world_model",
        "data_kind": "real_experimental_measurements_zero_doi_leakage",
        "data_sha256": data_sha,
        "counts": {
            "train_rows": len(tr_recs),
            "val_rows": len(va_recs),
            "test_rows": len(te_recs),
            "train_dois": len(tr_dois),
            "val_dois": len(va_dois),
            "test_dois": len(te_dois),
            "feature_dim_raw": int(x_tr_z.shape[1]),
            "feature_dim_rank_value": int(x_tr_aug.shape[1]),
            "oracle_top_q_mean_k_mS_cm": round(oracle_top_mean, 4),
        },
        "aggregated_wm_metrics": agg_wm,
        "aggregated_acquisition": agg_acq,
        "per_seed": per_seed,
    }


# ---------------------------------------------------------------------------
# Experiment B: Real Embodied Robot Frames Multi-Step World Model Scaling
# ---------------------------------------------------------------------------


class _RobotDynamicsMember(nn.Module):
    """Residual state-delta predictor `(s_t, a_t) -> (delta_s_norm, log_var)`."""

    def __init__(self, s_dim: int, a_dim: int, d_hidden: int) -> None:
        super().__init__()
        self.s_dim = s_dim
        self.inp = nn.Sequential(nn.Linear(s_dim + a_dim, d_hidden), nn.LayerNorm(d_hidden), nn.GELU())
        self.b1 = nn.Sequential(nn.Linear(d_hidden, d_hidden), nn.LayerNorm(d_hidden), nn.GELU())
        self.head = nn.Linear(d_hidden, s_dim * 2)

    def forward(self, s_norm: torch.Tensor, a_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.inp(torch.cat([s_norm, a_norm], dim=-1))
        h = h + 0.5 * self.b1(h)
        out = self.head(h)
        delta = out[:, : self.s_dim]
        log_var = torch.clamp(out[:, self.s_dim :], -6.0, 2.5)
        return s_norm + delta, log_var


def _build_episode_sequences(df_sub: pd.DataFrame, horizon: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack chronological episode windows `(S_0, A_seq[H], S_seq[H])`."""
    s0_list, a_seq_list, sn_seq_list = [], [], []
    for _ep, g_raw in df_sub.groupby("episode", sort=False):
        g = g_raw.sort_values("t", kind="mergesort")
        if len(g) < horizon:
            continue
        st = np.stack(g["state"].to_numpy()).astype(np.float32)
        ac = np.stack(g["action"].to_numpy()).astype(np.float32)
        nx = np.stack(g["next_state"].to_numpy()).astype(np.float32)
        stride = 2 if len(g) > 120 else 1
        for i in range(0, len(g) - horizon + 1, stride):
            s0_list.append(st[i])
            a_seq_list.append(ac[i : i + horizon])
            sn_seq_list.append(nx[i : i + horizon])
    return (
        np.asarray(s0_list, dtype=np.float32),
        np.asarray(a_seq_list, dtype=np.float32),
        np.asarray(sn_seq_list, dtype=np.float32),
    )


def _split_robot_episodes(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    """Partition a robot dataset into strictly episode-disjoint `(train, cal, eval)` splits.

    When the parquet lacks a `test` split (e.g. `lerobot/droid_100`), `val` serves as the
    held-out evaluation split and a strictly disjoint subset of `train` episodes (~15%, min 3)
    is carved out for split-conformal calibration and excluded from training at every `frac`.
    """
    raw_tr = df[df["split"] == "train"]
    if (df["split"] == "test").any():
        eval_split = "test"
        tr_df = raw_tr
        cal_df = df[df["split"] == "val"]
        te_df = df[df["split"] == "test"]
    else:
        eval_split = "val"
        te_df = df[df["split"] == "val"]
        raw_tr_eps = sorted(raw_tr["episode"].unique().tolist())
        n_cal = max(3, int(round(0.15 * len(raw_tr_eps))))
        n_cal = min(n_cal, max(1, len(raw_tr_eps) - 3))
        cal_eps = set(raw_tr_eps[-n_cal:])
        tr_eps = set(raw_tr_eps[:-n_cal])
        tr_df = raw_tr[raw_tr["episode"].isin(tr_eps)]
        cal_df = raw_tr[raw_tr["episode"].isin(cal_eps)]

    tr_ep_set = set(tr_df["episode"].unique().tolist())
    cal_ep_set = set(cal_df["episode"].unique().tolist())
    te_ep_set = set(te_df["episode"].unique().tolist())
    assert tr_ep_set and cal_ep_set and te_ep_set
    assert tr_ep_set.isdisjoint(cal_ep_set), "Calibration episodes must be disjoint from training episodes"
    assert tr_ep_set.isdisjoint(te_ep_set), "Eval episodes must be disjoint from training episodes"
    assert cal_ep_set.isdisjoint(te_ep_set), "Calibration episodes must be disjoint from eval episodes"
    return tr_df, cal_df, te_df, eval_split


def run_robot_frames_scaling_benchmark(
    *,
    seeds: tuple[int, ...] = (0, 1),
    spec: BioWorldV2Spec | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Run Experiment B on real `lerobot/droid_100` & `lerobot/toto` (20,517 frames)."""
    cfg = spec or BioWorldV2Spec()
    dev = torch.device(device)
    rf_path = REPO_ROOT / "data" / "v0" / "robot_frames.parquet"
    rf_sha = hashlib.sha256(rf_path.read_bytes()).hexdigest()
    df_all = pd.read_parquet(rf_path)

    horizons = (1, 5, 10, 20)
    results_by_robot: dict[str, Any] = {}

    for repo_name in ("lerobot/droid_100", "lerobot/toto"):
        df = df_all[df_all["repo"] == repo_name].copy()
        tr_full, cal_df, te_df, eval_split = _split_robot_episodes(df)
        tr_ep_list = sorted(int(e) for e in tr_full["episode"].unique().tolist())
        cal_ep_list = sorted(int(e) for e in cal_df["episode"].unique().tolist())
        te_ep_list = sorted(int(e) for e in te_df["episode"].unique().tolist())

        # Fixed full-train evaluation scale for apples-to-apples MSE/AURC reporting across baselines & fracs
        # (excludes cal_df and te_df; each scaling fraction fits its own model normalization on sub_df only).
        s_tr_1 = np.stack(tr_full["state"].to_numpy()).astype(np.float32)
        a_tr_1 = np.stack(tr_full["action"].to_numpy()).astype(np.float32)
        n_tr_1 = np.stack(tr_full["next_state"].to_numpy()).astype(np.float32)
        s_mu_eval = s_tr_1.mean(axis=0)
        s_sd_eval = np.maximum(s_tr_1.std(axis=0), 1e-4)
        a_mu_eval = a_tr_1.mean(axis=0)
        a_sd_eval = np.maximum(a_tr_1.std(axis=0), 1e-4)

        s_dim, a_dim = s_tr_1.shape[1], a_tr_1.shape[1]

        # Linear Ridge 1-step dynamics baseline (fit on tr_full only, rolled out autoregressively)
        sa_lin = np.concatenate([(s_tr_1 - s_mu_eval) / s_sd_eval, (a_tr_1 - a_mu_eval) / a_sd_eval], axis=1).astype(np.float64)
        y_lin = ((n_tr_1 - s_tr_1) / s_sd_eval).astype(np.float64)
        w_lin, _ = _fit_ridge_cv(sa_lin, y_lin)

        # Build raw evaluation and calibration windows at max horizon 20
        s0_te, a_te_seq, sn_te_seq = _build_episode_sequences(te_df, 20)
        s0_te_eval_z = (s0_te - s_mu_eval) / s_sd_eval
        a_te_eval_z = (a_te_seq - a_mu_eval) / a_sd_eval
        sn_te_eval_z = (sn_te_seq - s_mu_eval) / s_sd_eval

        s0_ca, a_ca_seq, sn_ca_seq = _build_episode_sequences(cal_df, 20)

        # Copy-state and linear-ridge baselines across horizons (in fixed eval standardized units)
        copy_mse: dict[str, float] = {}
        ridge_mse: dict[str, float] = {}
        cur_lin = s0_te_eval_z.copy()
        for k in range(1, 21):
            cur_lin = cur_lin + _predict_ridge(w_lin, np.concatenate([cur_lin, a_te_eval_z[:, k - 1]], axis=1))
            if k in horizons:
                copy_mse[f"k{k}"] = round(float(np.mean((s0_te_eval_z - sn_te_eval_z[:, k - 1]) ** 2)), 4)
                ridge_mse[f"k{k}"] = round(float(np.mean((cur_lin - sn_te_eval_z[:, k - 1]) ** 2)), 4)

        # Episode data-scaling curve (10%, 25%, 50%, 100% of strictly disjoint tr_full episodes)
        unique_eps = sorted(tr_full["episode"].unique().tolist())
        scaling_curve: list[dict[str, Any]] = []
        final_ens_metrics: dict[str, Any] = {}

        for frac in cfg.robot_scaling_fracs:
            n_ep_use = max(3, int(round(len(unique_eps) * frac)))
            use_eps = set(unique_eps[:n_ep_use])
            assert use_eps.isdisjoint(set(cal_ep_list)) and use_eps.isdisjoint(set(te_ep_list))
            sub_df = tr_full[tr_full["episode"].isin(use_eps)]

            # Fit per-fraction normalization stats strictly on `sub_df` (no leakage from remaining train eps)
            s_sub = np.stack(sub_df["state"].to_numpy()).astype(np.float32)
            a_sub = np.stack(sub_df["action"].to_numpy()).astype(np.float32)
            s_mu_f = s_sub.mean(axis=0)
            s_sd_f = np.maximum(s_sub.std(axis=0), 1e-4)
            a_mu_f = a_sub.mean(axis=0)
            a_sd_f = np.maximum(a_sub.std(axis=0), 1e-4)

            s0_tr, a_tr_seq, sn_tr_seq = _build_episode_sequences(sub_df, cfg.robot_train_horizon)
            s0_tr_z = (s0_tr - s_mu_f) / s_sd_f
            a_tr_z = (a_tr_seq - a_mu_f) / a_sd_f
            sn_tr_z = (sn_tr_seq - s_mu_f) / s_sd_f

            s0_te_f_z = (s0_te - s_mu_f) / s_sd_f
            a_te_f_z = (a_te_seq - a_mu_f) / a_sd_f
            sn_te_f_z = (sn_te_seq - s_mu_f) / s_sd_f

            s0_ca_f_z = (s0_ca - s_mu_f) / s_sd_f
            a_ca_f_z = (a_ca_seq - a_mu_f) / a_sd_f
            sn_ca_f_z = (sn_ca_seq - s_mu_f) / s_sd_f

            horizon_mses: dict[str, list[float]] = {f"k{k}": [] for k in horizons}
            cov10_list, aurc10_list = [], []
            n_params_total = 0
            for seed in seeds:
                n_mem = cfg.robot_ensemble_size
                members: list[_RobotDynamicsMember] = []
                ds = TensorDataset(
                    torch.tensor(s0_tr_z, dtype=torch.float32),
                    torch.tensor(a_tr_z, dtype=torch.float32),
                    torch.tensor(sn_tr_z, dtype=torch.float32),
                )
                dl = DataLoader(ds, batch_size=cfg.robot_batch_size, shuffle=True)
                for m_i in range(n_mem):
                    _set_seed(seed + 53 * m_i + int(frac * 1000))
                    m = _RobotDynamicsMember(s_dim, a_dim, cfg.robot_hidden_dim).to(dev)
                    opt = torch.optim.AdamW(m.parameters(), lr=cfg.robot_lr, weight_decay=1e-4)
                    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.robot_epochs))
                    m.train()
                    for _ in range(cfg.robot_epochs):
                        for sb, ab, nb in dl:
                            sb, ab, nb = sb.to(dev), ab.to(dev), nb.to(dev)
                            cur = sb
                            loss_total = torch.tensor(0.0, device=dev)
                            for h in range(cfg.robot_train_horizon):
                                pred, lv = m(cur, ab[:, h])
                                tgt = nb[:, h]
                                mse = F.mse_loss(pred, tgt)
                                nll = 0.5 * (torch.exp(-lv) * (pred - tgt).pow(2) + lv).mean()
                                loss_total = loss_total + (0.75 * mse + 0.25 * nll) / float(cfg.robot_train_horizon)
                                cur = pred
                            opt.zero_grad()
                            loss_total.backward()
                            torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                            opt.step()
                        sched.step()
                    m.eval()
                    members.append(m)

                def _rollout_ens(s0_arr: np.ndarray, a_seq_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                    with torch.no_grad():
                        s_in = torch.tensor(s0_arr, dtype=torch.float32, device=dev)
                        a_in = torch.tensor(a_seq_arr, dtype=torch.float32, device=dev)
                        all_preds = []
                        all_vars = []
                        for m in members:
                            cur = s_in
                            traj = []
                            v_traj = []
                            for h in range(a_in.shape[1]):
                                cur, lv = m(cur, a_in[:, h])
                                traj.append(cur.cpu().numpy())
                                v_traj.append(np.exp(lv.cpu().numpy()))
                            all_preds.append(np.stack(traj, axis=1))
                            all_vars.append(np.stack(v_traj, axis=1))
                        pm = np.stack(all_preds, axis=0)
                        vm = np.stack(all_vars, axis=0)
                        mean_p = pm.mean(axis=0)
                        std_p = np.sqrt(np.maximum(pm.var(axis=0) + vm.mean(axis=0), 1e-6))
                        return mean_p, std_p

                p_te_f, sd_te_f = _rollout_ens(s0_te_f_z, a_te_f_z)
                p_te_raw = p_te_f * s_sd_f + s_mu_f
                p_te_eval_z = (p_te_raw - s_mu_eval) / s_sd_eval
                for k in horizons:
                    horizon_mses[f"k{k}"].append(float(np.mean((p_te_eval_z[:, k - 1] - sn_te_eval_z[:, k - 1]) ** 2)))

                # Strictly out-of-sample split-conformal calibration on disjoint `cal_df` at horizon k=10
                p_ca_f, sd_ca_f = _rollout_ens(s0_ca_f_z, a_ca_f_z)
                err_ca10_f = np.linalg.norm(p_ca_f[:, 9] - sn_ca_f_z[:, 9], axis=1)
                unc_ca10_f = np.linalg.norm(sd_ca_f[:, 9], axis=1)
                q10 = _conformal_quantile(err_ca10_f / np.maximum(unc_ca10_f, 0.05), cfg.conformal_alpha)
                err_te10_f = np.linalg.norm(p_te_f[:, 9] - sn_te_f_z[:, 9], axis=1)
                unc_te10_f = np.linalg.norm(sd_te_f[:, 9], axis=1)
                cov10_list.append(float(np.mean(err_te10_f <= q10 * np.maximum(unc_te10_f, 0.05))))

                err_te10_eval = np.linalg.norm(p_te_eval_z[:, 9] - sn_te_eval_z[:, 9], axis=1)
                aurc10_list.append(_aurc(err_te10_eval, unc_te10_f))
                n_params_total = sum(p.numel() for m in members for p in m.parameters())

            if frac >= 1.0:
                final_ens_metrics = {
                    "horizon_mse": {hk: round(float(np.mean(vals)), 4) for hk, vals in horizon_mses.items()},
                    "horizon_mse_std": {hk: round(float(np.std(vals)), 4) for hk, vals in horizon_mses.items()},
                    "n_params_total": n_params_total,
                }

            scaling_curve.append(
                {
                    "train_frac": frac,
                    "n_train_episodes": n_ep_use,
                    "n_train_windows": int(len(s0_tr_z)),
                    "k1_norm_mse_mean": round(float(np.mean(horizon_mses["k1"])), 4),
                    "k10_norm_mse_mean": round(float(np.mean(horizon_mses["k10"])), 4),
                    "k20_norm_mse_mean": round(float(np.mean(horizon_mses["k20"])), 4),
                    "k10_conformal_90_coverage": round(float(np.mean(cov10_list)), 4),
                    "k10_selective_aurc": round(float(np.mean(aurc10_list)), 4),
                }
            )

        results_by_robot[repo_name] = {
            "eval_split": eval_split,
            "n_train_episodes_pool": len(tr_ep_list),
            "n_cal_episodes": len(cal_ep_list),
            "n_eval_episodes": len(te_ep_list),
            "train_episodes": tr_ep_list,
            "cal_episodes": cal_ep_list,
            "eval_episodes": te_ep_list,
            "episode_overlap_counts": {
                "train_cal": len(set(tr_ep_list) & set(cal_ep_list)),
                "train_eval": len(set(tr_ep_list) & set(te_ep_list)),
                "cal_eval": len(set(cal_ep_list) & set(te_ep_list)),
            },
            "n_cal_windows_k20": int(len(s0_ca)),
            "n_test_windows_k20": int(len(s0_te)),
            "state_dim": s_dim,
            "action_dim": a_dim,
            "copy_state_mse": copy_mse,
            "linear_ridge_mse": ridge_mse,
            "full_ensemble": final_ens_metrics,
            "data_scaling_curve": scaling_curve,
        }

    return {
        "experiment": "robot_frames_real_multistep_dynamics_scaling",
        "data_kind": "real_robot_trajectories_episode_disjoint",
        "data_sha256": rf_sha,
        "robots": results_by_robot,
    }


def run_bioworld_decision_v2_suite(
    *,
    seeds: tuple[int, ...] = (0, 1, 2),
    robot_seeds: tuple[int, ...] = (0, 1),
    spec: BioWorldV2Spec | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    cfg = spec or BioWorldV2Spec()
    exp_a = run_calisol_active_decision_benchmark(seeds=seeds, spec=cfg, device=device)
    exp_b = run_robot_frames_scaling_benchmark(seeds=robot_seeds, spec=cfg, device=device)
    return {
        "schema_version": "labbench-bioworld-decision/v2",
        "device": device,
        "spec": asdict(cfg),
        "seeds_calisol": list(seeds),
        "seeds_robot": list(robot_seeds),
        "experiment_a_calisol23": exp_a,
        "experiment_b_robot_frames": exp_b,
    }
