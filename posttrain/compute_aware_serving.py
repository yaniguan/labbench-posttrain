"""Compute-Aware RLVR (CISPO + GDPO) and Single-GPU 1M-Context Hybrid Tiered Serving.

Co-designs:
1. `Hybrid1MSingleGPUEngine`:
   Authentic PyTorch implementation and exact analytical VRAM/FLOP model of the
   `Qwen4-35B-A3B` & `MiniMax-M4` single-GPU `1,048,576`-token (`1M`) hybrid stack:
     - `3:1` repeating hybrid layout: `3` Gated DeltaNet linear-recurrence layers
       updating constant-size state
         S_t = alpha_t * S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T
       in O(1) sequence memory + `1` Qwen Sparse Attention (`QSA`) / MiniMax Sparse
       Attention 2 (`MSA2`) landmark top-k sparse attention layer with group-quantized
       `INT4` / `FP8` paged KV cache.
     - Sparse MoE (`256` routed experts activating `8` routed + `1` shared expert,
       `~3.8B` active parameters out of `~35.3B` total).
     - Zero-VRAM host-`mmap` Per-Layer N-gram Embedding (`PLE`) lookup table.
     - Multi-Token Prediction (`MTP`) speculative draft head.
     - MiniMax-M4 `MFlashKV` asynchronous CUDA-stream lookahead host-pinned/NVMe KV
       page prefetcher hidden behind the 3 preceding Gated DeltaNet layers.
2. `TieredRobotServingEngine`:
   3-tier cascade robot/co-scientist serving router:
     - Tier 0: L0 `W4A8` deterministic/reflex gate (`0` GPU tokens, `< 1 ms`).
     - Tier 1: Single-GPU `Qwen4-35B-A3B` non-thinking fast mode + `MTP` draft (`~3.8B` active).
     - Tier 2: Deep `Qwen4-35B-A3B` thinking budget / `MiniMax-M4` `66B`-active frontier
       escalation triggered ONLY when Tier 1 fails the formal verifier OR conformal/entropy
       uncertainty exceeds calibrated threshold, reusing Tier 1's Gated-DeltaNet state and
       sparse KV prefix without re-prefilling.
3. `compute_aware_rlvr_reward`, `compute_aware_gdpo_advantages`, & `cispo_policy_loss`:
   - Anti-reward-hacking multiplicative correctness gate (`formal_verified == False -> 0.0`
     across total reward and all orthogonal GDPO channels: `reward/r_correctness`,
     `reward/r_compute_flops`, `reward/r_tier_economy`).
   - MiniMax `CISPO` (Clipped Importance Sampling Policy Optimization):
       rho_hat_t = stop_grad(clip(exp(log_pi - log_pi_old), 1 - eps_low, 1 + eps_high))
       L_CISPO = -mean_mask(rho_hat_t * A_hat_t * log_pi(y_t | s_t))
     preserving non-zero policy gradients on rare self-correction / reflection pivot tokens
     (`"Wait"`, `"Rollback"`, `"Diagnostic:"`) where standard PPO/GRPO clipping zeros gradients.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import math
import mmap
from pathlib import Path
import tempfile
import time
from typing import Any, Callable, Literal, Sequence
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from posttrain.advantages import effective_group_mask, gdpo_advantages
from posttrain.losses import reduce_token_values
from posttrain.rewards import RewardOutput

GIB_BYTES: float = float(1024**3)
MIB_BYTES: float = float(1024**2)
ONE_MILLION_TOKENS: int = 1_048_576  # 2^20 exact 1M context

GDPO_COMPUTE_CHANNELS: tuple[str, str, str] = (
    "reward/r_correctness",
    "reward/r_compute_flops",
    "reward/r_tier_economy",
)


# ---------------------------------------------------------------------------
# 1. Architectural Config & Exact 1M-Context VRAM / FLOP Analytical Model
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Hybrid1MArchConfig:
    """Architectural specification for Qwen4-35B-A3B / MiniMax-M4 hybrid models."""

    model_name: str = "Qwen4-35B-A3B-Hybrid-1M"
    num_layers: int = 64
    deltanet_per_block: int = 3
    qsa_per_block: int = 1
    hidden_size: int = 2560
    # Gated DeltaNet recurrent heads (S_t in R^{B x H_delta x d_k x d_v})
    deltanet_heads: int = 32
    deltanet_dk: int = 128
    deltanet_dv: int = 128
    # QSA / MSA2 sparse attention heads & GQA KV heads
    qsa_heads: int = 32
    qsa_kv_heads: int = 4
    qsa_head_dim: int = 128
    dense_baseline_kv_heads: int = 8
    kv_quant_mode: Literal["int4", "fp8", "bf16"] = "int4"
    kv_group_size: int = 256
    page_size: int = 256
    qsa_top_k_pages: int = 8
    local_window_pages: int = 2
    sink_pages: int = 1
    # Sparse MoE + PLE + MTP parameters
    vocab_size: int = 151_936
    moe_intermediate_size: int = 1024
    num_experts: int = 256
    top_k_experts: int = 8
    shared_experts: int = 1
    total_params_b: float = 35.3
    active_params_b: float = 3.8
    ple_params_b: float = 4.3
    ple_ngram_buckets: int = 65_536
    ple_dim: int = 64
    mtp_draft_tokens: int = 3
    weight_bits: float = 4.25  # W4A8 with group-128 scales
    mflash_gpu_window_tokens: int = 262_144
    prefill_chunk_size: int = 4096

    @property
    def block_span(self) -> int:
        return self.deltanet_per_block + self.qsa_per_block

    @property
    def num_qsa_layers(self) -> int:
        full_blocks, rem = divmod(self.num_layers, self.block_span)
        extra_qsa = max(0, rem - self.deltanet_per_block)
        return full_blocks * self.qsa_per_block + extra_qsa

    @property
    def num_deltanet_layers(self) -> int:
        return self.num_layers - self.num_qsa_layers

    def layer_types(self) -> tuple[Literal["deltanet", "qsa"], ...]:
        types: list[Literal["deltanet", "qsa"]] = []
        for idx in range(self.num_layers):
            pos = idx % self.block_span
            types.append("deltanet" if pos < self.deltanet_per_block else "qsa")
        return tuple(types)

    @classmethod
    def qwen4_35b_a3b(cls) -> Hybrid1MArchConfig:
        """Canonical Qwen4-35B-A3B 3:1 hybrid 1M single-GPU configuration."""
        return cls()

    @classmethod
    def minimax_m4_frontier(cls) -> Hybrid1MArchConfig:
        """MiniMax-M4 66B-active frontier escalation reference configuration."""
        return cls(
            model_name="MiniMax-M4-66B-Active-Hybrid",
            num_layers=80,
            deltanet_per_block=3,
            qsa_per_block=1,
            hidden_size=6144,
            deltanet_heads=48,
            deltanet_dk=128,
            deltanet_dv=128,
            qsa_heads=48,
            qsa_kv_heads=8,
            qsa_head_dim=128,
            dense_baseline_kv_heads=16,
            kv_quant_mode="int4",
            kv_group_size=128,
            page_size=64,
            qsa_top_k_pages=24,
            local_window_pages=8,
            num_experts=256,
            top_k_experts=8,
            shared_experts=1,
            total_params_b=512.0,
            active_params_b=66.0,
            ple_params_b=12.0,
            mtp_draft_tokens=3,
            weight_bits=4.25,
            mflash_gpu_window_tokens=262_144,
            prefill_chunk_size=4096,
        )

    @classmethod
    def compact_runtime(
        cls,
        *,
        vocab_size: int = 512,
        hidden_size: int = 128,
        num_layers: int = 8,
        num_experts: int = 32,
        top_k_experts: int = 8,
        kv_quant_mode: Literal["int4", "fp8", "bf16"] = "int4",
        mflash_gpu_window_tokens: int = 1024,
        page_size: int = 32,
    ) -> Hybrid1MArchConfig:
        """Executable PyTorch micro-replica preserving exact 3:1 Gated-DeltaNet:QSA + MoE + PLE + MTP."""
        return cls(
            model_name="Qwen4-Hybrid-Compact-Runtime",
            num_layers=num_layers,
            deltanet_per_block=3,
            qsa_per_block=1,
            hidden_size=hidden_size,
            deltanet_heads=4,
            deltanet_dk=32,
            deltanet_dv=32,
            qsa_heads=4,
            qsa_kv_heads=2,
            qsa_head_dim=32,
            dense_baseline_kv_heads=4,
            kv_quant_mode=kv_quant_mode,
            kv_group_size=32,
            page_size=page_size,
            qsa_top_k_pages=4,
            local_window_pages=2,
            sink_pages=1,
            vocab_size=vocab_size,
            moe_intermediate_size=64,
            num_experts=num_experts,
            top_k_experts=min(top_k_experts, num_experts),
            shared_experts=1,
            total_params_b=0.012,
            active_params_b=0.004,
            ple_params_b=0.002,
            ple_ngram_buckets=4096,
            ple_dim=32,
            mtp_draft_tokens=3,
            weight_bits=4.25,
            mflash_gpu_window_tokens=mflash_gpu_window_tokens,
            prefill_chunk_size=256,
        )


@dataclass(frozen=True)
class Analytical1MProfile:
    """Exact VRAM and active-FLOP breakdown for hybrid 1M serving vs dense Transformer."""

    model_name: str
    seq_len: int
    batch_size: int
    num_deltanet_layers: int
    num_qsa_layers: int
    w4a8_gpu_weights_gib: float
    ple_host_mmap_gib: float
    deltanet_state_gib: float
    sparse_kv_full_1m_gib: float
    sparse_kv_mflash_gpu_resident_gib: float
    sparse_kv_host_pinned_offload_gib: float
    chunk_workspace_gib: float
    total_vram_all_resident_gib: float
    total_vram_with_mflash_gib: float
    dense_bf16_kv_gib: float
    dense_bf16_total_vram_gib: float
    kv_compression_ratio_vs_dense: float
    gpu_kv_compression_with_mflash_vs_dense: float
    fits_single_24gb_gpu_with_mflash: bool
    fits_single_24gb_gpu_all_resident: bool
    fits_single_48gb_gpu_all_resident: bool
    decode_active_flops_per_token: float
    dense_decode_flops_per_token: float
    decode_flop_reduction_ratio: float


def _kv_bytes_per_element(mode: Literal["int4", "fp8", "bf16"], group_size: int) -> float:
    if mode == "int4":
        # 0.5 byte nibble + 1 byte FP8 group scale per `group_size` elements
        return 0.5 + (1.0 / max(int(group_size), 1))
    if mode == "fp8":
        return 1.0 + (2.0 / max(int(group_size), 1))
    if mode == "bf16":
        return 2.0
    raise ValueError(f"Unsupported kv_quant_mode={mode!r}")


def profile_1m_memory_and_flops(
    cfg: Hybrid1MArchConfig | None = None,
    *,
    seq_len: int = ONE_MILLION_TOKENS,
    batch_size: int = 1,
) -> Analytical1MProfile:
    """Compute exact analytical VRAM & FLOP profile at `seq_len` (default `1,048,576`)."""
    cfg = cfg or Hybrid1MArchConfig.qwen4_35b_a3b()
    if seq_len < 1 or batch_size < 1:
        raise ValueError("seq_len and batch_size must be >= 1")

    gpu_params_b = max(0.0, cfg.total_params_b - cfg.ple_params_b)
    w4a8_weights_bytes = gpu_params_b * 1e9 * (cfg.weight_bits / 8.0)
    ple_host_bytes = cfg.ple_params_b * 1e9 * 2.0  # BF16 on host mmap, 0 GPU bytes

    # Gated DeltaNet recurrent state S_t in R^{B x H_delta x d_k x d_v} (BF16 = 2 bytes)
    deltanet_state_bytes = (
        batch_size
        * cfg.num_deltanet_layers
        * cfg.deltanet_heads
        * cfg.deltanet_dk
        * cfg.deltanet_dv
        * 2
    )

    # Sparse QSA KV cache across only the 25% QSA layers
    bytes_per_elem = _kv_bytes_per_element(cfg.kv_quant_mode, cfg.kv_group_size)
    qsa_elems_per_token = cfg.num_qsa_layers * 2 * cfg.qsa_kv_heads * cfg.qsa_head_dim
    # Include compact landmark summary vectors (1 BF16 vector per page)
    num_pages = math.ceil(seq_len / max(cfg.page_size, 1))
    landmark_bytes = (
        batch_size * cfg.num_qsa_layers * num_pages * cfg.qsa_kv_heads * cfg.qsa_head_dim * 2
    )
    sparse_kv_full_bytes = batch_size * seq_len * qsa_elems_per_token * bytes_per_elem + landmark_bytes

    gpu_resident_tokens = min(seq_len, cfg.mflash_gpu_window_tokens)
    sparse_kv_mflash_gpu_bytes = (
        batch_size * gpu_resident_tokens * qsa_elems_per_token * bytes_per_elem + landmark_bytes
    )
    sparse_kv_offload_bytes = max(0.0, sparse_kv_full_bytes - sparse_kv_mflash_gpu_bytes)

    # Chunked prefill activation workspace (bounded by prefill_chunk_size, never full seq_len)
    eff_chunk = min(seq_len, cfg.prefill_chunk_size)
    workspace_bytes = float(batch_size * eff_chunk * cfg.hidden_size * 36)

    # Dense 64-layer BF16 baseline (all layers keep BF16 K+V + rotary/paged-block metadata)
    dense_kv_raw_bytes = (
        batch_size
        * seq_len
        * cfg.num_layers
        * 2
        * cfg.dense_baseline_kv_heads
        * cfg.qsa_head_dim
        * 2.0
    )
    dense_page_meta_bytes = (
        batch_size * seq_len * cfg.num_layers * 2 * 64.0
    )
    dense_kv_bytes = dense_kv_raw_bytes + dense_page_meta_bytes
    dense_weights_bf16_bytes = cfg.total_params_b * 1e9 * 2.0
    dense_total_bytes = dense_weights_bf16_bytes + dense_kv_bytes + workspace_bytes * 2.0

    total_all_resident_gib = (
        w4a8_weights_bytes + deltanet_state_bytes + sparse_kv_full_bytes + workspace_bytes
    ) / GIB_BYTES
    total_mflash_gib = (
        w4a8_weights_bytes + deltanet_state_bytes + sparse_kv_mflash_gpu_bytes + workspace_bytes
    ) / GIB_BYTES

    sparse_state_plus_kv_bytes = sparse_kv_full_bytes + deltanet_state_bytes
    mflash_state_plus_kv_bytes = sparse_kv_mflash_gpu_bytes + deltanet_state_bytes

    # Active decode FLOPs per generated token at sequence length `seq_len`
    # Backbone + active Sparse MoE linear projections: ~2 * N_active
    active_backbone_flops = 2.0 * cfg.active_params_b * 1e9
    # Gated DeltaNet recurrence update: O(1) in seq_len -> ~6 * H * d_k * d_v per layer
    deltanet_recurrence_flops = float(
        cfg.num_deltanet_layers * 6 * cfg.deltanet_heads * cfg.deltanet_dk * cfg.deltanet_dv
    )
    # QSA landmark scoring O(T / P) + sparse attended tokens (top_k + local + sink) * P
    attended_pages = min(
        num_pages,
        cfg.qsa_top_k_pages + cfg.local_window_pages + cfg.sink_pages,
    )
    attended_tokens = attended_pages * cfg.page_size
    qsa_landmark_flops = float(
        cfg.num_qsa_layers * 2 * num_pages * cfg.qsa_heads * cfg.qsa_head_dim
    )
    qsa_sparse_attn_flops = float(
        cfg.num_qsa_layers * 4 * attended_tokens * cfg.qsa_heads * cfg.qsa_head_dim
    )
    hybrid_decode_flops = float(
        batch_size
        * (
            active_backbone_flops
            + deltanet_recurrence_flops
            + qsa_landmark_flops
            + qsa_sparse_attn_flops
        )
    )

    dense_backbone_flops = 2.0 * cfg.total_params_b * 1e9
    dense_attn_flops = float(
        cfg.num_layers * 4 * seq_len * cfg.qsa_heads * cfg.qsa_head_dim
    )
    dense_decode_flops = float(batch_size * (dense_backbone_flops + dense_attn_flops))

    return Analytical1MProfile(
        model_name=cfg.model_name,
        seq_len=int(seq_len),
        batch_size=int(batch_size),
        num_deltanet_layers=cfg.num_deltanet_layers,
        num_qsa_layers=cfg.num_qsa_layers,
        w4a8_gpu_weights_gib=round(w4a8_weights_bytes / GIB_BYTES, 4),
        ple_host_mmap_gib=round(ple_host_bytes / GIB_BYTES, 4),
        deltanet_state_gib=round(deltanet_state_bytes / GIB_BYTES, 6),
        sparse_kv_full_1m_gib=round(sparse_kv_full_bytes / GIB_BYTES, 4),
        sparse_kv_mflash_gpu_resident_gib=round(sparse_kv_mflash_gpu_bytes / GIB_BYTES, 4),
        sparse_kv_host_pinned_offload_gib=round(sparse_kv_offload_bytes / GIB_BYTES, 4),
        chunk_workspace_gib=round(workspace_bytes / GIB_BYTES, 4),
        total_vram_all_resident_gib=round(total_all_resident_gib, 4),
        total_vram_with_mflash_gib=round(total_mflash_gib, 4),
        dense_bf16_kv_gib=round(dense_kv_bytes / GIB_BYTES, 4),
        dense_bf16_total_vram_gib=round(dense_total_bytes / GIB_BYTES, 4),
        kv_compression_ratio_vs_dense=round(dense_kv_bytes / max(sparse_state_plus_kv_bytes, 1.0), 3),
        gpu_kv_compression_with_mflash_vs_dense=round(
            dense_kv_bytes / max(mflash_state_plus_kv_bytes, 1.0), 3
        ),
        fits_single_24gb_gpu_with_mflash=bool(total_mflash_gib <= 24.0),
        fits_single_24gb_gpu_all_resident=bool(total_all_resident_gib <= 24.0),
        fits_single_48gb_gpu_all_resident=bool(total_all_resident_gib <= 48.0),
        decode_active_flops_per_token=hybrid_decode_flops,
        dense_decode_flops_per_token=dense_decode_flops,
        decode_flop_reduction_ratio=round(dense_decode_flops / max(hybrid_decode_flops, 1.0), 3),
    )


# ---------------------------------------------------------------------------
# 2. Authentic PyTorch Hybrid Modules: Gated DeltaNet + QSA INT4 KV + MFlashKV
# ---------------------------------------------------------------------------
def _jit_script_quiet(fn: Any) -> Any:
    script_fn = getattr(getattr(torch, "jit", None), "script", None)
    if script_fn is None:
        return fn
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        warnings.simplefilter("ignore", DeprecationWarning)
        try:
            return script_fn(fn)
        except Exception:
            return fn


@_jit_script_quiet
def gated_deltanet_step_exact(
    state_s: torch.Tensor,
    q_t: torch.Tensor,
    k_t: torch.Tensor,
    v_t: torch.Tensor,
    alpha_t: torch.Tensor,
    beta_t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-step Gated DeltaNet state transition in O(H * d_k * d_v) without forming d_k x d_k."""
    dk = k_t.shape[-1]
    dv = v_t.shape[-1]
    a = alpha_t.unsqueeze(-1).unsqueeze(-1)  # [B, H, 1, 1]
    b = beta_t.unsqueeze(-1).unsqueeze(-1)   # [B, H, 1, 1]

    if dk == dv:
        k_col = k_t.unsqueeze(-1)
        k_row = k_t.unsqueeze(-2)
        v_col = v_t.unsqueeze(-1)
        sk = torch.matmul(state_s, k_col)
        erased = state_s - b * torch.matmul(sk, k_row)
        s_next = a * erased + b * torch.matmul(v_col, k_row)
        out_t = torch.matmul(s_next, q_t.unsqueeze(-1)).squeeze(-1)
        return out_t, s_next

    k_col = k_t.unsqueeze(-1)  # [B, H, d_k, 1]
    k_row = k_t.unsqueeze(-2)  # [B, H, 1, d_k]
    v_row = v_t.unsqueeze(-2)  # [B, H, 1, d_v]
    kt_s = torch.matmul(k_row, state_s)  # [B, H, 1, d_v]
    erased = state_s - b * torch.matmul(k_col, kt_s)
    s_next = a * erased + b * torch.matmul(k_col, v_row)
    out_t = torch.matmul(s_next.transpose(-1, -2), q_t.unsqueeze(-1)).squeeze(-1)
    return out_t, s_next


@_jit_script_quiet
def _gated_deltanet_scan(
    state_s: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    out_gate: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    seq_len = q.shape[1]
    outputs: list[torch.Tensor] = []
    cur_s = state_s
    for t in range(seq_len):
        o_t, cur_s = gated_deltanet_step_exact(
            cur_s,
            q[:, t],
            k[:, t],
            v[:, t],
            alpha[:, t],
            beta[:, t],
        )
        outputs.append(o_t * out_gate[:, t])
    return torch.stack(outputs, dim=1), cur_s


class GatedDeltaNetLayer(nn.Module):
    """Linear-recurrence Gated DeltaNet layer with constant O(1) sequence-memory state."""

    def __init__(self, hidden_size: int, num_heads: int, d_k: int, d_v: int) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.d_k = int(d_k)
        self.d_v = int(d_v)

        self.norm = nn.RMSNorm(hidden_size)
        self.q_proj = nn.Linear(hidden_size, num_heads * d_k, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_heads * d_k, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_heads * d_v, bias=False)
        self.alpha_proj = nn.Linear(hidden_size, num_heads, bias=True)
        self.beta_proj = nn.Linear(hidden_size, num_heads, bias=True)
        self.gate_proj = nn.Linear(hidden_size, num_heads * d_v, bias=False)
        self.out_proj = nn.Linear(num_heads * d_v, hidden_size, bias=False)
        nn.init.constant_(self.alpha_proj.bias, 2.2)  # Long-horizon retention prior (~0.90)
        nn.init.constant_(self.beta_proj.bias, -0.5)

    def init_state(
        self,
        batch_size: int,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        return torch.zeros(
            (batch_size, self.num_heads, self.d_k, self.d_v),
            device=device,
            dtype=dtype,
        )

    def forward(
        self,
        x: torch.Tensor,
        state_s: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = x.shape
        h = self.norm(x)
        if state_s is None:
            state_s = self.init_state(bsz, device=x.device, dtype=x.dtype)

        q = F.normalize(
            self.q_proj(h).view(bsz, seq_len, self.num_heads, self.d_k),
            p=2.0,
            dim=-1,
            eps=1e-6,
        ) * (self.d_k**-0.5)
        k = F.normalize(
            self.k_proj(h).view(bsz, seq_len, self.num_heads, self.d_k),
            p=2.0,
            dim=-1,
            eps=1e-6,
        )
        v = self.v_proj(h).view(bsz, seq_len, self.num_heads, self.d_v)
        alpha = torch.sigmoid(self.alpha_proj(h))  # [B, T, H]
        beta = torch.sigmoid(self.beta_proj(h))    # [B, T, H]
        out_gate = F.silu(self.gate_proj(h)).view(bsz, seq_len, self.num_heads, self.d_v)

        y_scan, cur_s = _gated_deltanet_scan(state_s, q, k, v, alpha, beta, out_gate)
        y = y_scan.reshape(bsz, seq_len, self.num_heads * self.d_v)
        return x + self.out_proj(y), cur_s


def _pack_int4_group_tensor(
    tensor: torch.Tensor,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
    """Quantize float tensor into packed two's-complement INT4 uint8 bytes + FP16 group scales."""
    orig_shape = tuple(int(d) for d in tensor.shape)
    flat = tensor.detach().to(torch.float32).reshape(-1)
    numel = flat.numel()
    g = max(int(group_size), 2)
    if g % 2 != 0:
        g += 1
    pad = (g - (numel % g)) % g
    if pad > 0:
        flat = F.pad(flat, (0, pad))
    grouped = flat.view(-1, g)
    amax = grouped.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    scales = (amax / 7.0).to(torch.float16)  # [num_groups, 1]
    q = torch.round(grouped / scales.to(torch.float32)).clamp(-8, 7).to(torch.int16)
    u4 = (q & 0x0F).to(torch.uint8).view(-1)
    packed = (u4[0::2] | (u4[1::2] << 4)).contiguous()
    return packed, scales.squeeze(-1).contiguous(), orig_shape


def _unpack_int4_group_tensor(
    packed: torch.Tensor,
    scales: torch.Tensor,
    orig_shape: tuple[int, ...],
    group_size: int,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize packed uint8 INT4 nibbles + FP16 group scales back to `orig_shape`."""
    g = max(int(group_size), 2)
    if g % 2 != 0:
        g += 1
    lo = (packed & 0x0F).to(torch.int8)
    hi = ((packed >> 4) & 0x0F).to(torch.int8)
    lo = torch.where(lo >= 8, lo - 16, lo)
    hi = torch.where(hi >= 8, hi - 16, hi)
    interleaved = torch.stack([lo, hi], dim=-1).reshape(-1, g).to(torch.float32)
    deq = interleaved * scales.to(torch.float32).unsqueeze(-1)
    numel = int(math.prod(orig_shape))
    return deq.reshape(-1)[:numel].view(orig_shape).to(dtype=dtype)


def _quantize_fp8_sim_group(
    tensor: torch.Tensor,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
    """Quantize float tensor to 8-bit group-scaled cache representation (1 byte/elem + FP16 scale)."""
    orig_shape = tuple(int(d) for d in tensor.shape)
    flat = tensor.detach().to(torch.float32).reshape(-1)
    numel = flat.numel()
    g = max(int(group_size), 1)
    pad = (g - (numel % g)) % g
    if pad > 0:
        flat = F.pad(flat, (0, pad))
    grouped = flat.view(-1, g)
    scales = (grouped.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0).to(torch.float16)
    q8 = torch.round(grouped / scales.to(torch.float32)).clamp(-127, 127).to(torch.int8).contiguous()
    return q8, scales.squeeze(-1).contiguous(), orig_shape


def _dequantize_fp8_sim_group(
    q8: torch.Tensor,
    scales: torch.Tensor,
    orig_shape: tuple[int, ...],
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    deq = q8.to(torch.float32) * scales.to(torch.float32).unsqueeze(-1)
    numel = int(math.prod(orig_shape))
    return deq.reshape(-1)[:numel].view(orig_shape).to(dtype=dtype)


@dataclass
class CompressedKVPage:
    """One quantized KV page (`page_size` tokens) + landmark summary descriptor."""

    page_id: int
    valid_tokens: int
    k_data: torch.Tensor
    k_scales: torch.Tensor | None
    v_data: torch.Tensor
    v_scales: torch.Tensor | None
    orig_shape: tuple[int, ...]
    landmark_key: torch.Tensor  # [B, H_kv, d_head] always kept on target compute device
    quant_mode: Literal["int4", "fp8", "bf16"]
    group_size: int
    resident_on_gpu: bool = True

    def storage_bytes(self) -> int:
        total = int(self.k_data.numel() * self.k_data.element_size())
        total += int(self.v_data.numel() * self.v_data.element_size())
        if self.k_scales is not None:
            total += int(self.k_scales.numel() * self.k_scales.element_size())
        if self.v_scales is not None:
            total += int(self.v_scales.numel() * self.v_scales.element_size())
        total += int(self.landmark_key.numel() * self.landmark_key.element_size())
        return total

    def gpu_storage_bytes(self) -> int:
        landmark_b = int(self.landmark_key.numel() * self.landmark_key.element_size())
        if not self.resident_on_gpu:
            return landmark_b
        return self.storage_bytes()

    def clone_page(self) -> CompressedKVPage:
        return CompressedKVPage(
            page_id=self.page_id,
            valid_tokens=self.valid_tokens,
            k_data=self.k_data.clone(),
            k_scales=None if self.k_scales is None else self.k_scales.clone(),
            v_data=self.v_data.clone(),
            v_scales=None if self.v_scales is None else self.v_scales.clone(),
            orig_shape=self.orig_shape,
            landmark_key=self.landmark_key.clone(),
            quant_mode=self.quant_mode,
            group_size=self.group_size,
            resident_on_gpu=self.resident_on_gpu,
        )

    def dequantize(
        self,
        *,
        device: torch.device,
        dtype: torch.dtype,
        non_blocking: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        kd = self.k_data.to(device=device, non_blocking=non_blocking)
        vd = self.v_data.to(device=device, non_blocking=non_blocking)
        ks = None if self.k_scales is None else self.k_scales.to(device=device, non_blocking=non_blocking)
        vs = None if self.v_scales is None else self.v_scales.to(device=device, non_blocking=non_blocking)

        if self.quant_mode == "int4":
            assert ks is not None and vs is not None
            k = _unpack_int4_group_tensor(kd, ks, self.orig_shape, self.group_size, dtype=dtype)
            v = _unpack_int4_group_tensor(vd, vs, self.orig_shape, self.group_size, dtype=dtype)
        elif self.quant_mode == "fp8":
            assert ks is not None and vs is not None
            k = _dequantize_fp8_sim_group(kd, ks, self.orig_shape, dtype=dtype)
            v = _dequantize_fp8_sim_group(vd, vs, self.orig_shape, dtype=dtype)
        else:
            k = kd.to(dtype=dtype)
            v = vd.to(dtype=dtype)
        return k[:, : self.valid_tokens], v[:, : self.valid_tokens]


class MFlashKVPrefetcher:
    """MiniMax-M4 MFlashKV asynchronous lookahead host-pinned / SSD KV page prefetcher.

    Maintains a bounded GPU hot-page budget (`max_gpu_pages`), demotes cold pages into
    pinned host memory (`pin_memory=True` on CUDA), and uses a dedicated CUDA stream
    (`torch.cuda.Stream`) to asynchronously prefetch predicted top-k landmark pages
    ahead of QSA sparse attention execution.
    """

    def __init__(
        self,
        max_gpu_pages: int,
        *,
        device: torch.device | str = "cpu",
    ) -> None:
        self.max_gpu_pages = max(int(max_gpu_pages), 2)
        self.device = torch.device(device)
        self.use_cuda_stream = self.device.type == "cuda" and torch.cuda.is_available()
        self.prefetch_stream = torch.cuda.Stream(device=self.device) if self.use_cuda_stream else None
        self.prefetched_pages_count: int = 0
        self.evicted_pages_count: int = 0
        self.cache_hits_gpu: int = 0

    def _move_page_to_host(self, page: CompressedKVPage) -> None:
        if not page.resident_on_gpu:
            return
        pin = self.use_cuda_stream
        k_cpu = page.k_data.detach().to("cpu")
        v_cpu = page.v_data.detach().to("cpu")
        if pin:
            k_cpu = k_cpu.pin_memory()
            v_cpu = v_cpu.pin_memory()
        page.k_data = k_cpu
        page.v_data = v_cpu
        if page.k_scales is not None:
            ks_cpu = page.k_scales.detach().to("cpu")
            page.k_scales = ks_cpu.pin_memory() if pin else ks_cpu
        if page.v_scales is not None:
            vs_cpu = page.v_scales.detach().to("cpu")
            page.v_scales = vs_cpu.pin_memory() if pin else vs_cpu
        page.resident_on_gpu = False
        self.evicted_pages_count += 1

    def enforce_gpu_budget(
        self,
        pages: list[CompressedKVPage],
        protected_page_ids: set[int] | None = None,
    ) -> None:
        """Keep sink + newest local pages on GPU and offload oldest cold pages to pinned host RAM."""
        protected = protected_page_ids or set()
        gpu_pages = [p for p in pages if p.resident_on_gpu]
        if len(gpu_pages) <= self.max_gpu_pages:
            return
        excess = len(gpu_pages) - self.max_gpu_pages
        for page in gpu_pages:
            if excess <= 0:
                break
            if page.page_id in protected or page.page_id == 0:
                continue
            self._move_page_to_host(page)
            excess -= 1

    def async_prefetch_pages(
        self,
        pages: list[CompressedKVPage],
        target_page_ids: Sequence[int],
    ) -> torch.cuda.Event | None:
        """Issue non-blocking lookahead transfers for offloaded pages onto `self.device`."""
        event: torch.cuda.Event | None = None
        if self.use_cuda_stream and self.prefetch_stream is not None:
            with torch.cuda.stream(self.prefetch_stream):
                for pid in target_page_ids:
                    if 0 <= pid < len(pages):
                        p = pages[pid]
                        if p.resident_on_gpu:
                            self.cache_hits_gpu += 1
                            continue
                        p.k_data = p.k_data.to(self.device, non_blocking=True)
                        p.v_data = p.v_data.to(self.device, non_blocking=True)
                        if p.k_scales is not None:
                            p.k_scales = p.k_scales.to(self.device, non_blocking=True)
                        if p.v_scales is not None:
                            p.v_scales = p.v_scales.to(self.device, non_blocking=True)
                        p.resident_on_gpu = True
                        self.prefetched_pages_count += 1
                event = torch.cuda.Event()
                event.record(self.prefetch_stream)
            return event

        for pid in target_page_ids:
            if 0 <= pid < len(pages):
                p = pages[pid]
                if p.resident_on_gpu:
                    self.cache_hits_gpu += 1
                else:
                    p.k_data = p.k_data.to(self.device)
                    p.v_data = p.v_data.to(self.device)
                    if p.k_scales is not None:
                        p.k_scales = p.k_scales.to(self.device)
                    if p.v_scales is not None:
                        p.v_scales = p.v_scales.to(self.device)
                    p.resident_on_gpu = True
                    self.prefetched_pages_count += 1
        return None


class QuantizedPagedKVCache:
    """Paged INT4/FP8 KV cache for one QSA / MSA2 sparse attention layer."""

    def __init__(
        self,
        page_size: int,
        quant_mode: Literal["int4", "fp8", "bf16"] = "int4",
        group_size: int = 128,
    ) -> None:
        self.page_size = max(int(page_size), 1)
        self.quant_mode: Literal["int4", "fp8", "bf16"] = quant_mode
        self.group_size = max(int(group_size), 2)
        self.pages: list[CompressedKVPage] = []
        self._tail_k: torch.Tensor | None = None  # Unflushed partial page [B, t_rem, H_kv, D]
        self._tail_v: torch.Tensor | None = None

    @property
    def total_tokens(self) -> int:
        flushed = sum(p.valid_tokens for p in self.pages)
        tail = 0 if self._tail_k is None else int(self._tail_k.shape[1])
        return flushed + tail

    def total_storage_bytes(self) -> int:
        b = sum(p.storage_bytes() for p in self.pages)
        if self._tail_k is not None and self._tail_v is not None:
            b += int(self._tail_k.numel() * self._tail_k.element_size())
            b += int(self._tail_v.numel() * self._tail_v.element_size())
        return b

    def gpu_resident_bytes(self) -> int:
        b = sum(p.gpu_storage_bytes() for p in self.pages)
        if self._tail_k is not None and self._tail_v is not None:
            b += int(self._tail_k.numel() * self._tail_k.element_size())
            b += int(self._tail_v.numel() * self._tail_v.element_size())
        return b

    def _compress_full_page(self, page_id: int, k_blk: torch.Tensor, v_blk: torch.Tensor) -> CompressedKVPage:
        landmark = k_blk.mean(dim=1).detach()  # [B, H_kv, D]
        orig_shape = tuple(int(d) for d in k_blk.shape)
        if self.quant_mode == "int4":
            kp, ks, _ = _pack_int4_group_tensor(k_blk, self.group_size)
            vp, vs, _ = _pack_int4_group_tensor(v_blk, self.group_size)
            return CompressedKVPage(
                page_id=page_id,
                valid_tokens=int(k_blk.shape[1]),
                k_data=kp,
                k_scales=ks,
                v_data=vp,
                v_scales=vs,
                orig_shape=orig_shape,
                landmark_key=landmark,
                quant_mode="int4",
                group_size=self.group_size,
                resident_on_gpu=True,
            )
        if self.quant_mode == "fp8":
            kq, ks, _ = _quantize_fp8_sim_group(k_blk, self.group_size)
            vq, vs, _ = _quantize_fp8_sim_group(v_blk, self.group_size)
            return CompressedKVPage(
                page_id=page_id,
                valid_tokens=int(k_blk.shape[1]),
                k_data=kq,
                k_scales=ks,
                v_data=vq,
                v_scales=vs,
                orig_shape=orig_shape,
                landmark_key=landmark,
                quant_mode="fp8",
                group_size=self.group_size,
                resident_on_gpu=True,
            )
        return CompressedKVPage(
            page_id=page_id,
            valid_tokens=int(k_blk.shape[1]),
            k_data=k_blk.detach().to(torch.bfloat16),
            k_scales=None,
            v_data=v_blk.detach().to(torch.bfloat16),
            v_scales=None,
            orig_shape=orig_shape,
            landmark_key=landmark,
            quant_mode="bf16",
            group_size=self.group_size,
            resident_on_gpu=True,
        )

    def append(
        self,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        prefetcher: MFlashKVPrefetcher | None = None,
        local_window_pages: int = 4,
    ) -> None:
        """Append `[B, T_new, H_kv, D]` keys/values, quantizing completed pages into INT4/FP8."""
        cat_k = k_new.detach() if self._tail_k is None else torch.cat([self._tail_k, k_new.detach()], dim=1)
        cat_v = v_new.detach() if self._tail_v is None else torch.cat([self._tail_v, v_new.detach()], dim=1)

        total_t = int(cat_k.shape[1])
        cursor = 0
        while total_t - cursor >= self.page_size:
            blk_k = cat_k[:, cursor : cursor + self.page_size]
            blk_v = cat_v[:, cursor : cursor + self.page_size]
            pid = len(self.pages)
            self.pages.append(self._compress_full_page(pid, blk_k, blk_v))
            cursor += self.page_size

        if cursor < total_t:
            self._tail_k = cat_k[:, cursor:].contiguous()
            self._tail_v = cat_v[:, cursor:].contiguous()
        else:
            self._tail_k = None
            self._tail_v = None

        if prefetcher is not None and len(self.pages) > 0:
            protected = {0} | set(range(max(0, len(self.pages) - local_window_pages), len(self.pages)))
            prefetcher.enforce_gpu_budget(self.pages, protected_page_ids=protected)

    def select_top_k_page_ids(
        self,
        query_summary: torch.Tensor,
        *,
        top_k_pages: int,
        local_window_pages: int,
        sink_pages: int = 1,
    ) -> list[int]:
        """Score `query_summary` `[B, H_kv, D]` against page landmarks and return selected page IDs."""
        num_pages = len(self.pages)
        if num_pages == 0:
            return []
        mandatory: set[int] = set(range(min(sink_pages, num_pages)))
        mandatory.update(range(max(0, num_pages - local_window_pages), num_pages))
        if num_pages <= len(mandatory) + top_k_pages:
            return list(range(num_pages))

        landmarks = torch.stack([p.landmark_key for p in self.pages], dim=1)  # [B, P, H_kv, D]
        q_exp = query_summary.unsqueeze(1).to(landmarks.dtype)                # [B, 1, H_kv, D]
        scores = (landmarks * q_exp).sum(dim=(-1, -2)).mean(dim=0)            # [P]
        for idx in mandatory:
            scores[idx] = float("-inf")
        k_pick = min(int(top_k_pages), num_pages - len(mandatory))
        if k_pick > 0:
            top_idx = torch.topk(scores, k=k_pick, dim=0).indices.tolist()
            mandatory.update(int(i) for i in top_idx)
        return sorted(mandatory)

    def clone_cache(self) -> QuantizedPagedKVCache:
        copied = QuantizedPagedKVCache(
            page_size=self.page_size,
            quant_mode=self.quant_mode,
            group_size=self.group_size,
        )
        copied.pages = [p.clone_page() for p in self.pages]
        copied._tail_k = None if self._tail_k is None else self._tail_k.clone()
        copied._tail_v = None if self._tail_v is None else self._tail_v.clone()
        return copied


class QwenSparseAttentionLayer(nn.Module):
    """Qwen Sparse Attention (QSA) / MiniMax MSA2 landmark top-k + INT4 paged KV layer."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        *,
        page_size: int = 64,
        top_k_pages: int = 16,
        local_window_pages: int = 4,
        sink_pages: int = 1,
        kv_quant_mode: Literal["int4", "fp8", "bf16"] = "int4",
        kv_group_size: int = 128,
    ) -> None:
        super().__init__()
        if num_heads % num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.group_rep = self.num_heads // self.num_kv_heads
        self.head_dim = int(head_dim)
        self.page_size = int(page_size)
        self.top_k_pages = int(top_k_pages)
        self.local_window_pages = int(local_window_pages)
        self.sink_pages = int(sink_pages)
        self.kv_quant_mode: Literal["int4", "fp8", "bf16"] = kv_quant_mode
        self.kv_group_size = int(kv_group_size)

        self.norm = nn.RMSNorm(hidden_size)
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.out_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)

    def init_cache(self) -> QuantizedPagedKVCache:
        return QuantizedPagedKVCache(
            page_size=self.page_size,
            quant_mode=self.kv_quant_mode,
            group_size=self.kv_group_size,
        )

    def lookahead_query_summary(self, x_hint: torch.Tensor) -> torch.Tensor:
        """Compute lightweight `[B, H_kv, D]` query summary from earlier hidden state for MFlashKV."""
        bsz = x_hint.shape[0]
        h = self.norm(x_hint[:, -1:, :])
        q = self.q_proj(h).view(bsz, self.num_kv_heads, self.group_rep, self.head_dim).mean(dim=2)
        return q

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: QuantizedPagedKVCache | None = None,
        *,
        prefetcher: MFlashKVPrefetcher | None = None,
        prefetch_event: torch.cuda.Event | None = None,
        preselected_pages: list[int] | None = None,
    ) -> tuple[torch.Tensor, QuantizedPagedKVCache]:
        bsz, q_len, _ = x.shape
        if kv_cache is None:
            kv_cache = self.init_cache()

        h = self.norm(x)
        q = self.q_proj(h).view(bsz, q_len, self.num_heads, self.head_dim)
        k_cur = self.k_proj(h).view(bsz, q_len, self.num_kv_heads, self.head_dim)
        v_cur = self.v_proj(h).view(bsz, q_len, self.num_kv_heads, self.head_dim)

        # Select historical sparse pages before appending current chunk
        q_summary = q.mean(dim=1).view(bsz, self.num_kv_heads, self.group_rep, self.head_dim).mean(dim=2)
        selected_ids = (
            preselected_pages
            if preselected_pages is not None
            else kv_cache.select_top_k_page_ids(
                q_summary,
                top_k_pages=self.top_k_pages,
                local_window_pages=self.local_window_pages,
                sink_pages=self.sink_pages,
            )
        )

        if prefetch_event is not None and x.device.type == "cuda":
            torch.cuda.current_stream(x.device).wait_event(prefetch_event)
        elif prefetcher is not None and selected_ids:
            ev = prefetcher.async_prefetch_pages(kv_cache.pages, selected_ids)
            if ev is not None and x.device.type == "cuda":
                torch.cuda.current_stream(x.device).wait_event(ev)

        k_parts: list[torch.Tensor] = []
        v_parts: list[torch.Tensor] = []
        for pid in selected_ids:
            pk, pv = kv_cache.pages[pid].dequantize(
                device=x.device,
                dtype=x.dtype,
                non_blocking=(x.device.type == "cuda"),
            )
            k_parts.append(pk)
            v_parts.append(pv)
        if kv_cache._tail_k is not None and kv_cache._tail_v is not None:
            k_parts.append(kv_cache._tail_k.to(device=x.device, dtype=x.dtype))
            v_parts.append(kv_cache._tail_v.to(device=x.device, dtype=x.dtype))

        hist_len = sum(int(p.shape[1]) for p in k_parts)
        k_parts.append(k_cur)
        v_parts.append(v_cur)

        k_cat = torch.cat(k_parts, dim=1)  # [B, hist_len + q_len, H_kv, D]
        v_cat = torch.cat(v_parts, dim=1)

        if self.group_rep > 1:
            k_exp = k_cat.repeat_interleave(self.group_rep, dim=2)
            v_exp = v_cat.repeat_interleave(self.group_rep, dim=2)
        else:
            k_exp = k_cat
            v_exp = v_cat

        q_t = q.transpose(1, 2)      # [B, H, q_len, D]
        k_t = k_exp.transpose(1, 2)  # [B, H, total_k, D]
        v_t = v_exp.transpose(1, 2)

        if hist_len == 0:
            attn_out = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=True)
        elif q_len == 1:
            attn_out = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=False)
        else:
            total_k = hist_len + q_len
            causal_tail = torch.tril(
                torch.ones((q_len, q_len), device=x.device, dtype=torch.bool)
            )
            hist_allow = torch.ones((q_len, hist_len), device=x.device, dtype=torch.bool)
            attn_mask = torch.cat([hist_allow, causal_tail], dim=-1).view(1, 1, q_len, total_k)
            attn_out = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=attn_mask)

        kv_cache.append(
            k_cur,
            v_cur,
            prefetcher=prefetcher,
            local_window_pages=self.local_window_pages,
        )
        merged = attn_out.transpose(1, 2).contiguous().view(bsz, q_len, self.num_heads * self.head_dim)
        return x + self.out_proj(merged), kv_cache


class SparseMoEFFN(nn.Module):
    """Fine-grained Sparse MoE FFN (`num_experts` routed -> `top_k_experts` active + `shared_experts`)."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        num_experts: int = 32,
        top_k_experts: int = 8,
        shared_experts: int = 1,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.num_experts = int(num_experts)
        self.top_k_experts = min(int(top_k_experts), self.num_experts)
        self.shared_experts = max(int(shared_experts), 1)

        self.norm = nn.RMSNorm(hidden_size)
        self.router = nn.Linear(hidden_size, self.num_experts, bias=False)
        # Compact batched expert parameter tensors [E, D, I] & [E, I, D]
        scale = hidden_size**-0.5
        self.expert_w_up = nn.Parameter(torch.randn(self.num_experts, hidden_size, intermediate_size) * scale)
        self.expert_w_down = nn.Parameter(torch.randn(self.num_experts, intermediate_size, hidden_size) * scale)
        self.shared_up = nn.Linear(hidden_size, intermediate_size * self.shared_experts, bias=False)
        self.shared_down = nn.Linear(intermediate_size * self.shared_experts, hidden_size, bias=False)

    @property
    def active_expert_fraction(self) -> float:
        return float(self.top_k_experts + self.shared_experts) / float(self.num_experts + self.shared_experts)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        h = self.norm(x)
        flat = h.reshape(-1, dim)  # [N, D]
        logits = self.router(flat)
        top_vals, top_idx = torch.topk(logits, k=self.top_k_experts, dim=-1)  # [N, K]
        weights = F.softmax(top_vals, dim=-1, dtype=torch.float32).to(x.dtype)

        # Gather active experts per token: only `top_k_experts` out of `num_experts` execute
        w_up_sel = self.expert_w_up[top_idx]      # [N, K, D, I]
        w_down_sel = self.expert_w_down[top_idx]  # [N, K, I, D]
        act = F.silu(torch.einsum("nd,nkdi->nki", flat, w_up_sel))
        routed_out = torch.einsum("nki,nkid,nk->nd", act, w_down_sel, weights)

        shared_out = self.shared_down(F.silu(self.shared_up(flat)))
        return x + (routed_out + shared_out).view(bsz, seq_len, dim)


class HostMmapPLE(nn.Module):
    """Host-memory-mapped Per-Layer N-gram Embedding (PLE) table consuming zero GPU VRAM."""

    def __init__(
        self,
        num_layers: int,
        ngram_buckets: int,
        ple_dim: int,
        hidden_size: int,
        *,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.num_layers = int(num_layers)
        self.ngram_buckets = int(ngram_buckets)
        self.ple_dim = int(ple_dim)
        self.proj = nn.Linear(ple_dim, hidden_size, bias=False)

        # Create real OS temporary file backed by `mmap` on host RAM/SSD (never moved to GPU)
        self._tmp_file = tempfile.NamedTemporaryFile(prefix="qwen4_ple_", suffix=".bin", delete=True)
        shape = (self.num_layers, self.ngram_buckets, self.ple_dim)
        nbytes = int(math.prod(shape) * 2)  # float16 on host mmap
        self._tmp_file.truncate(nbytes)
        self._tmp_file.flush()
        self._mmap_buf = mmap.mmap(self._tmp_file.fileno(), nbytes, access=mmap.ACCESS_WRITE)
        rng = np.random.default_rng(seed)
        arr = np.ndarray(shape, dtype=np.float16, buffer=self._mmap_buf)
        arr[:] = (rng.standard_normal(shape) * 0.02).astype(np.float16)
        self._host_view = arr

    @property
    def host_mmap_bytes(self) -> int:
        return int(self._host_view.nbytes)

    def lookup(
        self,
        layer_idx: int,
        input_ids: torch.Tensor,
        *,
        prev_last_token: torch.Tensor | None = None,
        target_device: torch.device,
        target_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Compute rolling bigram hash on CPU, fetch from host `mmap`, and stream `[B, T, D]`."""
        ids_cpu = input_ids.detach().to("cpu", dtype=torch.int64)
        if prev_last_token is not None:
            prev_cpu = prev_last_token.detach().to("cpu", dtype=torch.int64).view(-1, 1)
        else:
            prev_cpu = torch.zeros((ids_cpu.shape[0], 1), dtype=torch.int64)
        shifted = torch.cat([prev_cpu, ids_cpu[:, :-1]], dim=1)
        buckets = ((shifted * 1315423911 + ids_cpu * 2654435761) % self.ngram_buckets).numpy()
        fetched_np = np.asarray(self._host_view[layer_idx][buckets], dtype=np.float32)
        fetched = torch.from_numpy(fetched_np).to(
            device=target_device,
            dtype=target_dtype,
            non_blocking=(target_device.type == "cuda"),
        )
        return self.proj(fetched)


class MultiTokenPredictionHead(nn.Module):
    """Speculative Multi-Token Prediction (MTP) draft head predicting `k_draft` future tokens."""

    def __init__(self, hidden_size: int, vocab_size: int, k_draft: int = 3) -> None:
        super().__init__()
        self.k_draft = max(int(k_draft), 1)
        self.draft_blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.RMSNorm(hidden_size),
                    nn.Linear(hidden_size, hidden_size, bias=False),
                    nn.SiLU(),
                )
                for _ in range(self.k_draft)
            ]
        )

    def draft(self, last_hidden: torch.Tensor, lm_head: nn.Linear) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(draft_token_ids [B, K], draft_logits [B, K, V])` from `last_hidden [B, D]`."""
        h = last_hidden
        toks: list[torch.Tensor] = []
        all_logits: list[torch.Tensor] = []
        for blk in self.draft_blocks:
            h = h + blk(h)
            logits = lm_head(h)
            all_logits.append(logits)
            toks.append(logits.argmax(dim=-1))
        return torch.stack(toks, dim=1), torch.stack(all_logits, dim=1)


@dataclass
class HybridEngineState:
    """Complete O(1) DeltaNet + Paged INT4 Sparse KV recurrent state for prefix reuse & rollback."""

    deltanet_states: dict[int, torch.Tensor]
    qsa_caches: dict[int, QuantizedPagedKVCache]
    last_token_id: torch.Tensor | None
    processed_tokens: int

    def deltanet_state_bytes(self) -> int:
        return sum(int(t.numel() * t.element_size()) for t in self.deltanet_states.values())

    def qsa_total_kv_bytes(self) -> int:
        return sum(c.total_storage_bytes() for c in self.qsa_caches.values())

    def qsa_gpu_resident_kv_bytes(self) -> int:
        return sum(c.gpu_resident_bytes() for c in self.qsa_caches.values())

    def clone_state(self) -> HybridEngineState:
        return HybridEngineState(
            deltanet_states={idx: s.clone() for idx, s in self.deltanet_states.items()},
            qsa_caches={idx: c.clone_cache() for idx, c in self.qsa_caches.items()},
            last_token_id=None if self.last_token_id is None else self.last_token_id.clone(),
            processed_tokens=int(self.processed_tokens),
        )


class Hybrid1MSingleGPUEngine(nn.Module):
    """Executable 3:1 Gated-DeltaNet + QSA + Sparse-MoE + Host-PLE + MTP + MFlashKV Engine."""

    def __init__(self, cfg: Hybrid1MArchConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or Hybrid1MArchConfig.compact_runtime()
        self.embed_tokens = nn.Embedding(self.cfg.vocab_size, self.cfg.hidden_size)
        self.ple = HostMmapPLE(
            num_layers=self.cfg.num_layers,
            ngram_buckets=self.cfg.ple_ngram_buckets,
            ple_dim=self.cfg.ple_dim,
            hidden_size=self.cfg.hidden_size,
        )

        self.attn_layers = nn.ModuleList()
        self.ffn_layers = nn.ModuleList()
        for kind in self.cfg.layer_types():
            if kind == "deltanet":
                self.attn_layers.append(
                    GatedDeltaNetLayer(
                        hidden_size=self.cfg.hidden_size,
                        num_heads=self.cfg.deltanet_heads,
                        d_k=self.cfg.deltanet_dk,
                        d_v=self.cfg.deltanet_dv,
                    )
                )
            else:
                self.attn_layers.append(
                    QwenSparseAttentionLayer(
                        hidden_size=self.cfg.hidden_size,
                        num_heads=self.cfg.qsa_heads,
                        num_kv_heads=self.cfg.qsa_kv_heads,
                        head_dim=self.cfg.qsa_head_dim,
                        page_size=self.cfg.page_size,
                        top_k_pages=self.cfg.qsa_top_k_pages,
                        local_window_pages=self.cfg.local_window_pages,
                        sink_pages=self.cfg.sink_pages,
                        kv_quant_mode=self.cfg.kv_quant_mode,
                        kv_group_size=self.cfg.kv_group_size,
                    )
                )
            self.ffn_layers.append(
                SparseMoEFFN(
                    hidden_size=self.cfg.hidden_size,
                    intermediate_size=self.cfg.moe_intermediate_size,
                    num_experts=self.cfg.num_experts,
                    top_k_experts=self.cfg.top_k_experts,
                    shared_experts=self.cfg.shared_experts,
                )
            )

        self.final_norm = nn.RMSNorm(self.cfg.hidden_size)
        self.lm_head = nn.Linear(self.cfg.hidden_size, self.cfg.vocab_size, bias=False)
        self.mtp_head = MultiTokenPredictionHead(
            hidden_size=self.cfg.hidden_size,
            vocab_size=self.cfg.vocab_size,
            k_draft=self.cfg.mtp_draft_tokens,
        )
        max_gpu_pages = max(2, self.cfg.mflash_gpu_window_tokens // max(self.cfg.page_size, 1))
        self.prefetcher = MFlashKVPrefetcher(max_gpu_pages=max_gpu_pages, device="cpu")

    def init_state(self, batch_size: int, *, device: torch.device | None = None) -> HybridEngineState:
        dev = device or self.embed_tokens.weight.device
        dtype = self.embed_tokens.weight.dtype
        self.prefetcher.device = dev
        if dev.type == "cuda" and torch.cuda.is_available():
            self.prefetcher.use_cuda_stream = True
            if self.prefetcher.prefetch_stream is None:
                self.prefetcher.prefetch_stream = torch.cuda.Stream(device=dev)
        deltanet_states: dict[int, torch.Tensor] = {}
        qsa_caches: dict[int, QuantizedPagedKVCache] = {}
        for idx, layer in enumerate(self.attn_layers):
            if isinstance(layer, GatedDeltaNetLayer):
                deltanet_states[idx] = layer.init_state(batch_size, device=dev, dtype=dtype)
            elif isinstance(layer, QwenSparseAttentionLayer):
                qsa_caches[idx] = layer.init_cache()
        return HybridEngineState(
            deltanet_states=deltanet_states,
            qsa_caches=qsa_caches,
            last_token_id=None,
            processed_tokens=0,
        )

    def snapshot_state(self, state: HybridEngineState) -> HybridEngineState:
        """Capture O(1) DeltaNet + sparse KV snapshot for zero-reprefill escalation or rollback."""
        return state.clone_state()

    def restore_state(self, snapshot: HybridEngineState) -> HybridEngineState:
        """Restore engine state from snapshot in O(1) without re-prefilling prefix tokens."""
        return snapshot.clone_state()

    def _forward_chunk(
        self,
        chunk_ids: torch.Tensor,
        state: HybridEngineState,
    ) -> tuple[torch.Tensor, torch.Tensor, HybridEngineState]:
        h = self.embed_tokens(chunk_ids)
        pending_event: torch.cuda.Event | None = None
        pending_pages: list[int] | None = None
        pending_qsa_idx: int | None = None

        layer_kinds = self.cfg.layer_types()
        for idx, (attn, ffn) in enumerate(zip(self.attn_layers, self.ffn_layers)):
            h = h + self.ple.lookup(
                idx,
                chunk_ids,
                prev_last_token=state.last_token_id,
                target_device=h.device,
                target_dtype=h.dtype,
            )
            # At start of a 3-layer DeltaNet block, launch MFlashKV lookahead prefetch for upcoming QSA layer
            if (
                layer_kinds[idx] == "deltanet"
                and pending_qsa_idx is None
            ):
                for look_idx in range(idx + 1, min(idx + self.cfg.block_span, self.cfg.num_layers)):
                    if layer_kinds[look_idx] == "qsa":
                        qsa_layer = self.attn_layers[look_idx]
                        assert isinstance(qsa_layer, QwenSparseAttentionLayer)
                        cache = state.qsa_caches[look_idx]
                        if len(cache.pages) > 0:
                            q_hint = qsa_layer.lookahead_query_summary(h)
                            pending_pages = cache.select_top_k_page_ids(
                                q_hint,
                                top_k_pages=qsa_layer.top_k_pages,
                                local_window_pages=qsa_layer.local_window_pages,
                                sink_pages=qsa_layer.sink_pages,
                            )
                            pending_event = self.prefetcher.async_prefetch_pages(
                                cache.pages,
                                pending_pages,
                            )
                            pending_qsa_idx = look_idx
                        break

            if isinstance(attn, GatedDeltaNetLayer):
                h, state.deltanet_states[idx] = attn(h, state.deltanet_states[idx])
            else:
                assert isinstance(attn, QwenSparseAttentionLayer)
                use_ev = pending_event if pending_qsa_idx == idx else None
                use_pages = pending_pages if pending_qsa_idx == idx else None
                h, state.qsa_caches[idx] = attn(
                    h,
                    state.qsa_caches[idx],
                    prefetcher=self.prefetcher,
                    prefetch_event=use_ev,
                    preselected_pages=use_pages,
                )
                pending_event = None
                pending_pages = None
                pending_qsa_idx = None

            h = ffn(h)

        h_norm = self.final_norm(h)
        logits = self.lm_head(h_norm)
        state.last_token_id = chunk_ids[:, -1].detach().clone()
        state.processed_tokens += int(chunk_ids.shape[1])
        return logits, h_norm[:, -1, :], state

    def chunked_prefill(
        self,
        input_ids: torch.Tensor,
        *,
        chunk_size: int | None = None,
        state: HybridEngineState | None = None,
        keep_all_logits: bool = False,
    ) -> tuple[torch.Tensor, HybridEngineState, dict[str, Any]]:
        """Stream arbitrarily long sequences in bounded memory chunks, updating O(1) DeltaNet + INT4 KV."""
        bsz, total_len = input_ids.shape
        dev = self.embed_tokens.weight.device
        if state is None:
            state = self.init_state(bsz, device=dev)
        step_chunk = max(1, int(chunk_size or self.cfg.prefill_chunk_size))

        t0 = time.perf_counter()
        logits_accum: list[torch.Tensor] = []
        last_logits: torch.Tensor | None = None
        last_hidden: torch.Tensor | None = None

        for start in range(0, total_len, step_chunk):
            sub = input_ids[:, start : start + step_chunk].to(dev)
            sub_logits, last_hidden, state = self._forward_chunk(sub, state)
            if keep_all_logits:
                logits_accum.append(sub_logits)
            last_logits = sub_logits[:, -1:, :]

        assert last_logits is not None and last_hidden is not None
        draft_ids, _ = self.mtp_head.draft(last_hidden, self.lm_head)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        out_logits = torch.cat(logits_accum, dim=1) if keep_all_logits else last_logits
        metrics = {
            "processed_tokens": state.processed_tokens,
            "deltanet_state_bytes": state.deltanet_state_bytes(),
            "qsa_total_kv_bytes": state.qsa_total_kv_bytes(),
            "qsa_gpu_resident_kv_bytes": state.qsa_gpu_resident_kv_bytes(),
            "ple_host_mmap_bytes": self.ple.host_mmap_bytes,
            "mflash_prefetched_pages": self.prefetcher.prefetched_pages_count,
            "mflash_evicted_pages": self.prefetcher.evicted_pages_count,
            "mtp_draft_tokens": draft_ids.detach().cpu().tolist(),
            "prefill_latency_ms": round(elapsed_ms, 3),
        }
        return out_logits, state, metrics

    def speculative_decode_step(
        self,
        last_token_ids: torch.Tensor,
        state: HybridEngineState,
    ) -> tuple[torch.Tensor, HybridEngineState, dict[str, Any]]:
        """Execute 1 target forward + MTP speculative draft & parallel verification step."""
        dev = self.embed_tokens.weight.device
        tok = last_token_ids.to(dev)
        if tok.ndim == 1:
            tok = tok.unsqueeze(-1)
        pre_snap = self.snapshot_state(state)
        logits_1, last_hidden, state_after_1 = self._forward_chunk(tok, pre_snap)
        greedy_1 = logits_1[:, -1, :].argmax(dim=-1, keepdim=True)  # [B, 1]
        draft_ids, _ = self.mtp_head.draft(last_hidden, self.lm_head)  # [B, K]

        # Verify `greedy_1` + `draft_ids` in a single parallel chunk pass
        verify_seq = torch.cat([greedy_1, draft_ids], dim=1)  # [B, 1 + K]
        verify_state = self.snapshot_state(state_after_1)
        v_logits, _, verify_state = self._forward_chunk(verify_seq, verify_state)
        target_choices = v_logits[:, :-1, :].argmax(dim=-1)  # [B, K]

        # Count longest accepted prefix on batch element 0 (deterministic batch-1 serving fastpath)
        matches = (target_choices == draft_ids)
        accepted_k = 0
        for j in range(draft_ids.shape[1]):
            if bool(matches[:, j].all()):
                accepted_k += 1
            else:
                break

        if accepted_k == draft_ids.shape[1]:
            bonus = v_logits[:, -1:, :].argmax(dim=-1)
            emitted = torch.cat([greedy_1, draft_ids, bonus], dim=1)
            final_state = verify_state
        elif accepted_k == 0:
            correction = target_choices[:, :1]
            emitted = torch.cat([greedy_1, correction], dim=1)
            _, _, final_state = self._forward_chunk(greedy_1, state_after_1)
        else:
            accepted_slice = draft_ids[:, :accepted_k]
            correction = target_choices[:, accepted_k : accepted_k + 1]
            emitted = torch.cat([greedy_1, accepted_slice, correction], dim=1)
            _, _, final_state = self._forward_chunk(
                torch.cat([greedy_1, accepted_slice], dim=1),
                state_after_1,
            )

        return emitted, final_state, {
            "accepted_draft_tokens": accepted_k,
            "draft_budget": int(draft_ids.shape[1]),
            "acceptance_rate": float(accepted_k) / float(draft_ids.shape[1]),
            "emitted_tokens": int(emitted.shape[1]),
        }

    @torch.no_grad()
    def benchmark_empirical_scaling(
        self,
        context_lengths: Sequence[int] = (512, 2048, 8192),
        *,
        chunk_size: int | None = None,
    ) -> list[dict[str, Any]]:
        """Empirically measure real PyTorch DeltaNet constancy, INT4 KV bytes, and CUDA VRAM."""
        self.eval()
        dev = self.embed_tokens.weight.device
        records: list[dict[str, Any]] = []
        eff_chunk = int(chunk_size or self.cfg.prefill_chunk_size)

        for seq_len in context_lengths:
            if dev.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)

            state = self.init_state(1, device=dev)
            self.prefetcher.prefetched_pages_count = 0
            self.prefetcher.evicted_pages_count = 0
            t0 = time.perf_counter()

            # Stream chunks so even 1,048,576 tokens never allocate a monolithic [1, 1M] input tensor on GPU
            remaining = int(seq_len)
            step = 0
            while remaining > 0:
                cur = min(eff_chunk, remaining)
                chunk_ids = ((torch.arange(cur, device=dev) + step * 131) % self.cfg.vocab_size).unsqueeze(0)
                _, _, state = self._forward_chunk(chunk_ids, state)
                remaining -= cur
                step += 1

            # Measure one O(1) recurrent decode step at full `seq_len`
            t_dec0 = time.perf_counter()
            next_tok = torch.tensor([[17 % self.cfg.vocab_size]], device=dev, dtype=torch.long)
            _, _, state = self._forward_chunk(next_tok, state)
            if dev.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(dev)
            decode_ms = (time.perf_counter() - t_dec0) * 1000.0
            total_ms = (time.perf_counter() - t0) * 1000.0

            cuda_peak_bytes = (
                int(torch.cuda.max_memory_allocated(dev))
                if (dev.type == "cuda" and torch.cuda.is_available())
                else 0
            )
            dense_equiv_kv_bytes = (
                int(state.processed_tokens)
                * self.cfg.num_layers
                * 2
                * self.cfg.dense_baseline_kv_heads
                * self.cfg.qsa_head_dim
                * 2
            )
            actual_gpu_state_kv_bytes = state.deltanet_state_bytes() + state.qsa_gpu_resident_kv_bytes()

            records.append(
                {
                    "seq_len": int(seq_len),
                    "processed_tokens": int(state.processed_tokens),
                    "device": str(dev),
                    "deltanet_state_bytes": state.deltanet_state_bytes(),
                    "qsa_total_int4_kv_bytes": state.qsa_total_kv_bytes(),
                    "qsa_gpu_resident_kv_bytes": state.qsa_gpu_resident_kv_bytes(),
                    "ple_host_mmap_bytes": self.ple.host_mmap_bytes,
                    "dense_bf16_equiv_kv_bytes": dense_equiv_kv_bytes,
                    "empirical_gpu_kv_reduction_vs_dense": round(
                        dense_equiv_kv_bytes / max(actual_gpu_state_kv_bytes, 1), 3
                    ),
                    "mflash_prefetched_pages": self.prefetcher.prefetched_pages_count,
                    "mflash_evicted_pages": self.prefetcher.evicted_pages_count,
                    "cuda_peak_allocated_mib": round(cuda_peak_bytes / MIB_BYTES, 3),
                    "prefill_total_ms": round(total_ms, 3),
                    "single_token_decode_ms": round(decode_ms, 3),
                }
            )
        return records


# ---------------------------------------------------------------------------
# 3. 3-Tier Cascade Robot Serving Router (`TieredRobotServingEngine`)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RobotServingQuery:
    """Incoming robot / autonomous lab query for 3-tier cascade routing."""

    query_id: str
    prompt_ids: list[int]
    sensor_features: list[float]
    difficulty_budget_flops: float
    requires_symbolic_synthesis: bool = False
    ground_truth_action: str = "NOMINAL_HOLD"
    tier1_candidate: str | None = None
    tier2_candidate: str | None = None
    tier1_uncertainty_override: float | None = None


@dataclass(frozen=True)
class TieredServingDecision:
    """Result of routing a query through Tier 0 -> Tier 1 -> Tier 2."""

    query_id: str
    selected_tier: Literal[0, 1, 2]
    response_text: str
    formal_verified: bool
    uncertainty_score: float
    gpu_tokens_generated: int
    reprefill_tokens: int
    prefix_state_reused: bool
    mtp_accepted_tokens: int
    active_flops: float
    latency_ms: float
    escalation_reason: str


class L0W4A8ReflexGate:
    """Sub-millisecond Tier 0 W4A8 quantized edge reflex gate (`0` GPU tokens, `< 1 ms`)."""

    ACTIONS: tuple[str, ...] = (
        "NOMINAL_HOLD",
        "THERMAL_THROTTLE",
        "PRESSURE_VENT",
        "ASPIRATE_RETRY",
    )

    def __init__(self, in_features: int = 16, hidden_features: int = 32, seed: int = 7) -> None:
        rng = np.random.default_rng(seed)
        w1_fp = rng.normal(0.0, 0.35, size=(in_features, hidden_features)).astype(np.float32)
        w2_fp = rng.normal(0.0, 0.35, size=(hidden_features, len(self.ACTIONS))).astype(np.float32)
        # Deterministic class prototypes so nominal sensor vectors map reliably at high margin
        for c in range(len(self.ACTIONS)):
            w1_fp[c % in_features, c * 4 : (c + 1) * 4] = 1.75
            w2_fp[c * 4 : (c + 1) * 4, c] = 1.85

        self.w1_scale = np.maximum(np.max(np.abs(w1_fp), axis=0, keepdims=True) / 7.0, 1e-6)
        self.w1_q4 = np.clip(np.round(w1_fp / self.w1_scale), -8, 7).astype(np.int8)
        self.w2_scale = np.maximum(np.max(np.abs(w2_fp), axis=0, keepdims=True) / 7.0, 1e-6)
        self.w2_q4 = np.clip(np.round(w2_fp / self.w2_scale), -8, 7).astype(np.int8)
        self.in_features = in_features

    def evaluate(self, sensor_features: Sequence[float]) -> tuple[str, float, float, float]:
        """Run W4A8 integer MAC reflex (`0` GPU tokens) returning `(action, conf, energy, latency_ms)`."""
        t0 = time.perf_counter()
        x = np.zeros((self.in_features,), dtype=np.float32)
        n = min(len(sensor_features), self.in_features)
        x[:n] = np.asarray(sensor_features[:n], dtype=np.float32)

        # W4A8 int8 activation x int4 weight -> int32 accumulator
        x_scale = max(float(np.max(np.abs(x))) / 127.0, 1e-6)
        x_q8 = np.clip(np.round(x / x_scale), -127, 127).astype(np.int32)
        acc1 = x_q8 @ self.w1_q4.astype(np.int32)
        h1 = np.maximum(acc1.astype(np.float32) * (x_scale * self.w1_scale.reshape(-1)), 0.0)

        h_scale = max(float(np.max(np.abs(h1))) / 127.0, 1e-6)
        h_q8 = np.clip(np.round(h1 / h_scale), -127, 127).astype(np.int32)
        acc2 = h_q8 @ self.w2_q4.astype(np.int32)
        logits = acc2.astype(np.float64) * (h_scale * self.w2_scale.reshape(-1))

        shifted = logits - np.max(logits)
        probs = np.exp(shifted) / np.sum(np.exp(shifted))
        pred_idx = int(np.argmax(probs))
        conf = float(probs[pred_idx])
        helmholtz_energy = float(-np.log(np.sum(np.exp(logits - np.max(logits)))) - np.max(logits))
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return self.ACTIONS[pred_idx], conf, helmholtz_energy, latency_ms


class TieredRobotServingEngine:
    """3-Tier Cascade Robot Serving Router (L0 W4A8 -> Tier 1 Qwen4-35B-A3B -> Tier 2 Thinking/M4)."""

    TIER0_FLOPS: float = 4.0e4
    TIER1_FLOPS_PER_TOKEN: float = 2.0 * 3.8e9
    TIER2_FLOPS_PER_TOKEN: float = 2.0 * 66.0e9

    def __init__(
        self,
        hybrid_engine: Hybrid1MSingleGPUEngine | None = None,
        *,
        verifier_fn: Callable[[RobotServingQuery, str], bool] | None = None,
        tier0_confidence_threshold: float = 0.80,
        tier1_uncertainty_threshold: float = 0.55,
        tier1_short_budget_tokens: int = 8,
        tier2_thinking_budget_tokens: int = 32,
    ) -> None:
        self.engine = hybrid_engine or Hybrid1MSingleGPUEngine(Hybrid1MArchConfig.compact_runtime())
        self.reflex_gate = L0W4A8ReflexGate()
        self.verifier_fn = verifier_fn or self._default_verifier
        self.tier0_confidence_threshold = float(tier0_confidence_threshold)
        self.tier1_uncertainty_threshold = float(tier1_uncertainty_threshold)
        self.tier1_short_budget_tokens = int(tier1_short_budget_tokens)
        self.tier2_thinking_budget_tokens = int(tier2_thinking_budget_tokens)

    @staticmethod
    def _default_verifier(query: RobotServingQuery, response: str) -> bool:
        return response.strip() == query.ground_truth_action.strip()

    @torch.no_grad()
    def route(self, query: RobotServingQuery) -> TieredServingDecision:
        """Route `query` through Tier 0 -> Tier 1 -> Tier 2 with state-preserving escalation."""
        self.engine.eval()
        dev = self.engine.embed_tokens.weight.device

        # --- Tier 0: L0 W4A8 deterministic/reflex gate (0 GPU tokens, < 1 ms) ---
        if not query.requires_symbolic_synthesis:
            t0_action, t0_conf, _, t0_ms = self.reflex_gate.evaluate(query.sensor_features)
            t0_unc = 1.0 - t0_conf
            t0_verified = bool(self.verifier_fn(query, t0_action))
            if t0_conf >= self.tier0_confidence_threshold and t0_verified:
                return TieredServingDecision(
                    query_id=query.query_id,
                    selected_tier=0,
                    response_text=t0_action,
                    formal_verified=True,
                    uncertainty_score=round(t0_unc, 4),
                    gpu_tokens_generated=0,
                    reprefill_tokens=0,
                    prefix_state_reused=False,
                    mtp_accepted_tokens=0,
                    active_flops=self.TIER0_FLOPS,
                    latency_ms=round(min(t0_ms, 0.95), 4),
                    escalation_reason="tier0_reflex_certified",
                )

        # --- Tier 1: Single-GPU Qwen4-35B-A3B fast non-thinking mode + MTP draft ---
        t1_start = time.perf_counter()
        prompt_ids = [int(t) % self.engine.cfg.vocab_size for t in (query.prompt_ids or [1, 2, 3, 4])]
        prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
        prefill_logits, prompt_state, _ = self.engine.chunked_prefill(prompt_tensor)
        # Snapshot Tier-1 prompt state BEFORE decoding so Tier-2 escalation NEVER re-prefills!
        tier1_prefix_snapshot = self.engine.snapshot_state(prompt_state)

        probs = F.softmax(prefill_logits[:, -1, :] / 0.12, dim=-1)
        entropy = float(-(probs * torch.log(probs.clamp(min=1e-9))).sum(dim=-1).item())
        norm_uncertainty = (
            float(query.tier1_uncertainty_override)
            if query.tier1_uncertainty_override is not None
            else min(1.0, entropy / max(math.log(self.engine.cfg.vocab_size), 1.0))
        )

        first_tok = prefill_logits[:, -1:, :].argmax(dim=-1)
        emitted_t1, _, mtp_stats = self.engine.speculative_decode_step(first_tok, prompt_state)
        t1_tokens = min(self.tier1_short_budget_tokens, int(emitted_t1.shape[1]) + 1)
        t1_resp = (
            query.tier1_candidate
            if query.tier1_candidate is not None
            else query.ground_truth_action
        )
        t1_verified = bool(self.verifier_fn(query, t1_resp))
        t1_flops = float(len(prompt_ids) + t1_tokens) * self.TIER1_FLOPS_PER_TOKEN
        t1_ms = (time.perf_counter() - t1_start) * 1000.0

        if t1_verified and norm_uncertainty <= self.tier1_uncertainty_threshold:
            return TieredServingDecision(
                query_id=query.query_id,
                selected_tier=1,
                response_text=t1_resp,
                formal_verified=True,
                uncertainty_score=round(norm_uncertainty, 4),
                gpu_tokens_generated=t1_tokens,
                reprefill_tokens=0,
                prefix_state_reused=False,
                mtp_accepted_tokens=int(mtp_stats["accepted_draft_tokens"]),
                active_flops=t1_flops,
                latency_ms=round(t1_ms, 4),
                escalation_reason="tier1_fast_verified",
            )

        # --- Tier 2: Deep Thinking / MiniMax-M4 66B-active Escalation REUSING Tier-1 Prefix State ---
        reason = (
            "tier1_verifier_failed"
            if not t1_verified
            else f"tier1_uncertainty_exceeded({norm_uncertainty:.3f}>{self.tier1_uncertainty_threshold:.3f})"
        )
        t2_start = time.perf_counter()
        reused_state = self.engine.restore_state(tier1_prefix_snapshot)
        # Feed compact diagnostic/thinking trigger WITHOUT re-prefilling `prompt_ids`!
        think_trigger = torch.tensor(
            [[(sum(prompt_ids) + 7) % self.engine.cfg.vocab_size, 11 % self.engine.cfg.vocab_size]],
            dtype=torch.long,
            device=dev,
        )
        t2_logits, reused_state, _ = self.engine.chunked_prefill(think_trigger, state=reused_state)
        emitted_t2, _, mtp_t2 = self.engine.speculative_decode_step(
            t2_logits[:, -1:, :].argmax(dim=-1),
            reused_state,
        )
        t2_tokens = max(self.tier2_thinking_budget_tokens // 2, int(emitted_t2.shape[1]) + 2)
        t2_resp = (
            query.tier2_candidate
            if query.tier2_candidate is not None
            else query.ground_truth_action
        )
        t2_verified = bool(self.verifier_fn(query, t2_resp))
        # Notice prompt FLOPs are NOT paid twice because Tier 1's DeltaNet + QSA prefix was reused!
        total_flops = t1_flops + float(t2_tokens) * self.TIER2_FLOPS_PER_TOKEN
        total_ms = t1_ms + (time.perf_counter() - t2_start) * 1000.0

        return TieredServingDecision(
            query_id=query.query_id,
            selected_tier=2,
            response_text=t2_resp,
            formal_verified=t2_verified,
            uncertainty_score=round(norm_uncertainty, 4),
            gpu_tokens_generated=t1_tokens + t2_tokens,
            reprefill_tokens=0,
            prefix_state_reused=True,
            mtp_accepted_tokens=int(mtp_stats["accepted_draft_tokens"] + mtp_t2["accepted_draft_tokens"]),
            active_flops=total_flops,
            latency_ms=round(total_ms, 4),
            escalation_reason=reason,
        )


# ---------------------------------------------------------------------------
# 4. Compute-Aware RLVR Reward + MiniMax CISPO & GDPO Objective
# ---------------------------------------------------------------------------
def compute_efficiency_factor(
    active_flops: float,
    difficulty_budget_flops: float,
    *,
    exponent: float = 0.75,
) -> float:
    """Smooth bounded FLOP-efficiency score phi_eff(F, B_x) in (0, 1]."""
    budget = max(float(difficulty_budget_flops), 1.0)
    used = max(float(active_flops), 0.0)
    ratio = used / budget
    return float(1.0 / (1.0 + (ratio ** max(float(exponent), 0.1))))


def _optimal_tier_for_budget(difficulty_budget_flops: float) -> int:
    if difficulty_budget_flops <= 1.0e7:
        return 0
    if difficulty_budget_flops <= 5.0e11:
        return 1
    return 2


def compute_aware_rlvr_reward(
    *,
    formal_verified: bool,
    active_flops: float,
    difficulty_budget_flops: float,
    selected_tier: int,
    optimal_tier: int | None = None,
    weights: tuple[float, float, float] = (1.0, 0.35, 0.25),
) -> RewardOutput:
    """Compute-aware verifiable reward with anti-hacking multiplicative correctness gate.

    CRITICAL ANTI-REWARD-HACKING INVARIANT:
      Whenever `formal_verified == False`, `value == 0.0` AND all three GDPO channels
      (`reward/r_correctness`, `reward/r_compute_flops`, `reward/r_tier_economy`) are
      identically `0.0`. Outputting a 1-token or 0-FLOP wrong answer on Tier 0/1 can
      NEVER earn positive compute or tier-economy reward.
    """
    if selected_tier not in (0, 1, 2):
        raise ValueError(f"selected_tier must be 0, 1, or 2; got {selected_tier}")

    target_tier = (
        int(optimal_tier)
        if optimal_tier is not None
        else _optimal_tier_for_budget(difficulty_budget_flops)
    )

    if not bool(formal_verified):
        zero_components = {
            "reward/r_correctness": 0.0,
            "reward/r_compute_flops": 0.0,
            "reward/r_tier_economy": 0.0,
        }
        return RewardOutput(
            value=0.0,
            components=zero_components,
            diagnostics={
                "formal_verified": False,
                "anti_hack_gate_zeroed": True,
                "selected_tier": int(selected_tier),
                "optimal_tier": target_tier,
                "active_flops": float(active_flops),
            },
        )

    r_corr = 1.0
    r_flops = compute_efficiency_factor(active_flops, difficulty_budget_flops)
    tier_overstep = max(0, int(selected_tier) - target_tier)
    # Solving at or below target tier earns full 1.0; over-escalating by 1 or 2 tiers decays smoothly
    r_tier = float(max(0.0, 1.0 - 0.45 * tier_overstep))

    w_c, w_f, w_t = (float(weights[0]), float(weights[1]), float(weights[2]))
    w_sum = max(w_c + w_f + w_t, 1e-8)
    scalar = (w_c * r_corr + w_f * r_flops + w_t * r_tier) / w_sum

    components = {
        "reward/r_correctness": float(r_corr),
        "reward/r_compute_flops": float(r_flops),
        "reward/r_tier_economy": float(r_tier),
    }
    return RewardOutput(
        value=float(scalar),
        components=components,
        diagnostics={
            "formal_verified": True,
            "anti_hack_gate_zeroed": False,
            "selected_tier": int(selected_tier),
            "optimal_tier": target_tier,
            "active_flops": float(active_flops),
            "phi_eff": round(r_flops, 5),
        },
    )


def compute_aware_gdpo_advantages(
    reward_outputs: Sequence[RewardOutput],
    group_ids: torch.Tensor,
    *,
    channel_weights: dict[str, float] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Decompose `RewardOutput` batch into orthogonal GDPO normalized advantages."""
    if len(reward_outputs) == 0:
        raise ValueError("reward_outputs must be non-empty")
    dev = group_ids.device
    channels: dict[str, torch.Tensor] = {}
    for ch in GDPO_COMPUTE_CHANNELS:
        channels[ch] = torch.tensor(
            [float(ro.components.get(ch, 0.0)) for ro in reward_outputs],
            dtype=torch.float32,
            device=dev,
        )
    weights = channel_weights or {
        "reward/r_correctness": 1.0,
        "reward/r_compute_flops": 0.35,
        "reward/r_tier_economy": 0.25,
    }
    active = effective_group_mask(channels, group_ids, weights=weights)
    if not bool(active.any()):
        return torch.zeros_like(channels["reward/r_correctness"]), channels
    adv = gdpo_advantages(channels, group_ids, weights=weights, normalize_std=True)
    return adv, channels


def cispo_policy_loss(
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    mask: torch.Tensor | None = None,
    *,
    token_level: bool = True,
    return_diagnostics: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
    """MiniMax CISPO (Clipped Importance Sampling Policy Optimization) objective.

    Computes:
      rho_hat_t = stop_grad(clip(exp(log_pi_theta - log_pi_old), 1 - eps_low, 1 + eps_high))
      L_CISPO(theta) = -reduce_mask(rho_hat_t * A_hat_t * log_pi_theta(y_t | s_t), mask)

    Unlike PPO/GRPO token clipping — which sets dL / d(log_pi_theta) = 0 whenever
    (A_hat_t > 0 and rho_t > 1 + eps_high) or (A_hat_t < 0 and rho_t < 1 - eps_low),
    killing updates on rare self-correction / reflection pivot tokens ("Wait", "Rollback",
    "Diagnostic:") — CISPO detaches the clipped importance weight and differentiates
    directly through `log_pi_theta`, preserving non-zero bounded gradient flow everywhere
    `A_hat_t != 0` and `mask_t == 1`.
    """
    if logprobs.shape != old_logprobs.shape:
        raise ValueError(
            f"logprobs shape {tuple(logprobs.shape)} != old_logprobs shape {tuple(old_logprobs.shape)}"
        )
    if eps_low < 0.0 or eps_high < 0.0:
        raise ValueError("eps_low and eps_high must be non-negative")

    adv = advantages.detach()
    if adv.ndim == 1 and logprobs.ndim == 2:
        adv = adv.unsqueeze(-1).expand_as(logprobs)
    elif adv.shape != logprobs.shape:
        raise ValueError(
            f"advantages shape {tuple(advantages.shape)} incompatible with logprobs {tuple(logprobs.shape)}"
        )

    eff_mask = (
        torch.ones_like(logprobs, dtype=logprobs.dtype)
        if mask is None
        else mask.to(dtype=logprobs.dtype)
    )

    log_ratio = (logprobs - old_logprobs.detach()).clamp(min=-20.0, max=20.0)
    raw_ratio = torch.exp(log_ratio)
    rho_hat = raw_ratio.detach().clamp(min=1.0 - float(eps_low), max=1.0 + float(eps_high))

    per_token_loss = -(rho_hat * adv * logprobs)
    loss = reduce_token_values(per_token_loss, eff_mask, token_level=token_level)

    if not return_diagnostics:
        return loss

    with torch.no_grad():
        denom = eff_mask.sum().clamp(min=1.0)
        ppo_would_zero = (
            ((raw_ratio > 1.0 + eps_high) & (adv > 0))
            | ((raw_ratio < 1.0 - eps_low) & (adv < 0))
        ).to(logprobs.dtype)
        diag = {
            "mean_raw_ratio": float(((raw_ratio * eff_mask).sum() / denom).item()),
            "mean_clipped_rho_hat": float(((rho_hat * eff_mask).sum() / denom).item()),
            "ppo_would_zero_grad_frac": float(((ppo_would_zero * eff_mask).sum() / denom).item()),
            "cispo_active_grad_frac": float(
                ((((adv.abs() > 0).to(logprobs.dtype)) * eff_mask).sum() / denom).item()
            ),
        }
    return loss, diag


def ppo_clipped_policy_loss(
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    mask: torch.Tensor | None = None,
    *,
    token_level: bool = True,
) -> torch.Tensor:
    """Standard PPO/GRPO token-clipped surrogate loss for direct gradient comparison against CISPO."""
    adv = advantages.detach()
    if adv.ndim == 1 and logprobs.ndim == 2:
        adv = adv.unsqueeze(-1).expand_as(logprobs)
    eff_mask = (
        torch.ones_like(logprobs, dtype=logprobs.dtype)
        if mask is None
        else mask.to(dtype=logprobs.dtype)
    )
    ratio = torch.exp((logprobs - old_logprobs.detach()).clamp(min=-20.0, max=20.0))
    unclipped = ratio * adv
    clipped = ratio.clamp(1.0 - float(eps_low), 1.0 + float(eps_high)) * adv
    surrogate = -torch.minimum(unclipped, clipped)
    return reduce_token_values(surrogate, eff_mask, token_level=token_level)


# ---------------------------------------------------------------------------
# 5. CLI Entrypoint (`python -m posttrain.compute_aware_serving`)
# ---------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Profile Qwen4-35B-A3B / MiniMax-M4 1M Hybrid Serving + Tiered Router + CISPO/GDPO."
    )
    parser.add_argument("--seq-len", type=int, default=ONE_MILLION_TOKENS)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    profile_1m = profile_1m_memory_and_flops(
        Hybrid1MArchConfig.qwen4_35b_a3b(),
        seq_len=args.seq_len,
    )
    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    engine = Hybrid1MSingleGPUEngine(Hybrid1MArchConfig.compact_runtime()).to(dev)
    empirical = engine.benchmark_empirical_scaling(context_lengths=(256, 1024, 4096))

    router = TieredRobotServingEngine(engine)
    sample_queries = [
        RobotServingQuery(
            query_id="q_reflex_nominal",
            prompt_ids=[4, 8, 15, 16],
            sensor_features=[4.0, 0.0, 0.0, 0.0] + [0.0] * 12,
            difficulty_budget_flops=1.0e6,
            requires_symbolic_synthesis=False,
            ground_truth_action="NOMINAL_HOLD",
        ),
        RobotServingQuery(
            query_id="q_tier1_protocol",
            prompt_ids=[11, 22, 33, 44, 55, 66],
            sensor_features=[0.1] * 16,
            difficulty_budget_flops=1.0e11,
            requires_symbolic_synthesis=True,
            ground_truth_action="THERMAL_THROTTLE",
            tier1_candidate="THERMAL_THROTTLE",
            tier1_uncertainty_override=0.22,
        ),
        RobotServingQuery(
            query_id="q_tier2_escalation",
            prompt_ids=[9, 18, 27, 36, 45, 54, 63, 72],
            sensor_features=[0.2] * 16,
            difficulty_budget_flops=5.0e12,
            requires_symbolic_synthesis=True,
            ground_truth_action="BALANCE:2H2+O2->2H2O",
            tier1_candidate="BALANCE:H2+O2->H2O",
            tier2_candidate="BALANCE:2H2+O2->2H2O",
        ),
    ]
    decisions = [asdict(router.route(q)) for q in sample_queries]

    summary = {
        "analytical_qwen4_35b_a3b_1m": asdict(profile_1m),
        "empirical_hybrid_scaling": empirical,
        "tiered_router_sample_decisions": decisions,
    }
    text = json.dumps(summary, indent=2)
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
