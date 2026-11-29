"""Protocol-boundary sequence packing (`protocol_pack_seq_len`) vs naive padding for SFT and DPO.

Resolves the cross-example causal leakage noted in `posttrain/batching.py` by combining:
  1. Step-boundary-aware prompt truncation (`encode_protocol_example`) so multi-step wet-lab
     procedures and `[ANSWER_START]` instructions are not sliced mid-step.
  2. Deterministic Best-Fit Decreasing (`OBFD`) bin-packing (`obfd_pack_sequences`) into
     `pack_seq_len` (default `2048`) whole-protocol bins without splitting individual protocols.
  3. Per-protocol `position_ids` reset (`0 .. L_m - 1` for every packed protocol `m`) so RoPE /
     learned positional embeddings match standalone single-sequence execution.
  4. 4D additive block-diagonal causal attention mask (`(B_bins, 1, S, S)`) guaranteeing exact
     `0.0` cross-protocol and pad attention leakage under both `sdpa` and `eager` attention.
  5. Both token-averaged completion NLL (`protocol_pack_tok_norm`) and equal-per-protocol
     normalized completion NLL (`protocol_pack_seq_norm`), preventing 700-token `GEN`/`ORD`
     completions from drowning out 25-token `PQA`/`ERR` completions.

Supported 5 batching / packing modes across SFT and DPO:
  1. `naive_global_pad`        : Fixed `max_seq_len` padding with 2D `attention_mask`.
  2. `naive_dynamic_pad`       : Micro-batch dynamic padding (`collate` to batch max) with 2D mask.
  3. `naive_concat_unmasked`   : OBFD concatenation into `pack_seq_len` bins with standard 2D causal
                                 attention and monotonic `position_ids` (cross-protocol leakage ablation).
  4. `protocol_pack_tok_norm`  : OBFD + step-boundary truncation + `position_ids` reset + 4D block-diagonal
                                 causal mask + token-averaged completion loss.
  5. `protocol_pack_seq_norm`  : Identical protocol-boundary 4D packing + equal-per-protocol normalized
                                 completion loss (`L = (1/M) sum_m (1/|C_m|) sum_{t in C_m} ell_{m,t}`).
     (`protocol_pack_dpo` is supported in DPO as the canonical 4D-packed DPO mode with configurable
      `average_logprobs`.)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import random
import time
from typing import Any

import torch

from posttrain.batching import (
    clone_frozen,
    maybe_lora,
    model_device,
    snapshot_state,
    states_equal,
    trainable_count,
)
from posttrain.kl import DEFAULT_KL_COEF, warn_if_kl_disabled
from posttrain.losses import dpo_loss, likelihood_displacement, token_logprobs
from posttrain.metrics import grad_norm

PACKING_MODES: tuple[str, ...] = (
    "naive_global_pad",
    "naive_dynamic_pad",
    "naive_concat_unmasked",
    "protocol_pack_tok_norm",
    "protocol_pack_seq_norm",
)

DPO_PACKING_MODES: tuple[str, ...] = (
    *PACKING_MODES,
    "protocol_pack_dpo",
)


@dataclass(frozen=True)
class PackedSegment:
    """One encoded `(prompt, completion)` protocol placed inside a packed bin."""

    orig_idx: int
    offset: int
    length: int
    ids: list[int]
    comp_mask: list[int]


@dataclass
class PackedBin:
    """A bin of whole protocol segments up to `capacity` tokens."""

    capacity: int
    segments: list[PackedSegment]
    used_tokens: int = 0

    @property
    def remaining(self) -> int:
        return self.capacity - self.used_tokens


@dataclass
class BatchPackingStats:
    """Exact token utilization and padding-waste accounting for a step or epoch."""

    mode: str
    n_protocols: int = 0
    n_bins: int = 0
    n_micro_batches: int = 0
    total_capacity_tokens: int = 0
    active_tokens: int = 0
    completion_tokens: int = 0
    pad_tokens: int = 0

    @property
    def pad_waste_pct(self) -> float:
        if self.total_capacity_tokens <= 0:
            return 0.0
        return 100.0 * float(self.pad_tokens) / float(self.total_capacity_tokens)

    @property
    def packing_efficiency(self) -> float:
        if self.total_capacity_tokens <= 0:
            return 0.0
        return float(self.active_tokens) / float(self.total_capacity_tokens)

    @property
    def mean_protocols_per_bin(self) -> float:
        if self.n_bins <= 0:
            return 0.0
        return float(self.n_protocols) / float(self.n_bins)

    def merge(self, other: "BatchPackingStats") -> None:
        self.n_protocols += other.n_protocols
        self.n_bins += other.n_bins
        self.n_micro_batches += other.n_micro_batches
        self.total_capacity_tokens += other.total_capacity_tokens
        self.active_tokens += other.active_tokens
        self.completion_tokens += other.completion_tokens
        self.pad_tokens += other.pad_tokens

    def to_dict(self) -> dict[str, Any]:
        base = asdict(self)
        base["pad_waste_pct"] = round(self.pad_waste_pct, 4)
        base["packing_efficiency"] = round(self.packing_efficiency, 6)
        base["mean_protocols_per_bin"] = round(self.mean_protocols_per_bin, 4)
        return base


def model_compute_dtype(model: torch.nn.Module) -> torch.dtype:
    """Floating-point dtype of the model's parameters/buffers for 4D additive masks."""
    for p in model.parameters():
        if p.is_floating_point():
            return p.dtype
    for b in model.buffers():
        if b.is_floating_point():
            return b.dtype
    return torch.float32


def _pad_token_id(tokenizer: Any) -> int:
    if getattr(tokenizer, "pad_token_id", None) is not None:
        return int(tokenizer.pad_token_id)
    if getattr(tokenizer, "eos_token_id", None) is not None:
        return int(tokenizer.eos_token_id)
    return 0


def _eos_token_id(tokenizer: Any) -> int:
    if getattr(tokenizer, "eos_token_id", None) is not None:
        return int(tokenizer.eos_token_id)
    return _pad_token_id(tokenizer)


def _step_boundary_truncate_prompt_ids(
    tokenizer: Any,
    prompt: str,
    full_prompt_ids: list[int],
    prompt_budget: int,
) -> list[int]:
    """Truncate a long protocol prompt on whole line/step boundaries rather than mid-step.

    Preserves the opening header line when it fits in `<= prompt_budget // 3` tokens and
    accumulates complete trailing step and formatting lines (`[ANSWER_START]` instructions,
    chat generation tags) from the end backward so neither step text nor answer tags are
    corrupted mid-line. Falls back to tail-token slicing only when a single line exceeds
    the remaining token budget.
    """
    if len(full_prompt_ids) <= prompt_budget:
        return full_prompt_ids
    if prompt_budget <= 0:
        return []

    lines = prompt.splitlines(keepends=True)
    if len(lines) <= 1:
        return full_prompt_ids[-prompt_budget:]

    line_ids = [tokenizer.encode(line, add_special_tokens=False) for line in lines]
    non_empty = [(idx, ids) for idx, ids in enumerate(line_ids) if ids]
    if len(non_empty) <= 1:
        return full_prompt_ids[-prompt_budget:]

    head_ids: list[int] = []
    start_floor = 0
    first_idx, first_ids = non_empty[0]
    if len(first_ids) <= max(1, prompt_budget // 3) and len(non_empty) >= 3:
        head_ids = first_ids
        start_floor = first_idx + 1

    rem = prompt_budget - len(head_ids)
    kept_tail_chunks: list[list[int]] = []
    used_tail = 0
    for idx in range(len(line_ids) - 1, start_floor - 1, -1):
        ids = line_ids[idx]
        if not ids:
            continue
        if used_tail + len(ids) <= rem:
            kept_tail_chunks.append(ids)
            used_tail += len(ids)
        else:
            if not kept_tail_chunks and not head_ids:
                # Even the very last line exceeds prompt_budget: keep its tail tokens.
                return ids[-prompt_budget:]
            break

    kept_tail_chunks.reverse()
    out = head_ids + [tok for chunk in kept_tail_chunks for tok in chunk]
    if not out:
        return full_prompt_ids[-prompt_budget:]
    return out[-prompt_budget:]


def encode_protocol_example(
    tokenizer: Any,
    prompt: str,
    completion: str,
    max_length: int,
    *,
    step_boundary_truncate: bool = True,
) -> tuple[list[int], list[int]]:
    """Encode `(prompt, completion + eos)` with optional step-boundary-aware prompt truncation.

    Guarantees at least 1 prompt token (so `logits[prompt_len - 1]` predicts the first
    completion token) and at least 1 completion token, with total length `<= max_length`.
    """
    if max_length < 2:
        raise ValueError(f"max_length must be >= 2, got {max_length}")
    eos_id = _eos_token_id(tokenizer)
    prompt_ids = list(tokenizer.encode(prompt, add_special_tokens=False))
    if not prompt_ids:
        prompt_ids = [eos_id]
    comp_ids = list(tokenizer.encode(completion, add_special_tokens=False)) + [eos_id]

    if len(prompt_ids) + len(comp_ids) > max_length:
        comp_budget = min(
            len(comp_ids),
            max(1, max_length - min(len(prompt_ids), max(1, max_length // 2))),
        )
        comp_ids = comp_ids[:comp_budget]
        prompt_budget = max(1, max_length - len(comp_ids))
        if step_boundary_truncate:
            prompt_ids = _step_boundary_truncate_prompt_ids(
                tokenizer, prompt, prompt_ids, prompt_budget
            )
        else:
            prompt_ids = prompt_ids[-prompt_budget:]
        if not prompt_ids:
            prompt_ids = [eos_id]

    ids = prompt_ids + comp_ids
    comp_mask = [0] * len(prompt_ids) + [1] * len(comp_ids)
    return ids, comp_mask


def obfd_pack_sequences(
    encoded_items: list[tuple[int, list[int], list[int]]],
    pack_seq_len: int,
) -> list[PackedBin]:
    """Deterministic Best-Fit Decreasing (OBFD) whole-protocol bin packing.

    Args:
        encoded_items: List of `(orig_idx, ids, comp_mask)` where `len(ids) <= pack_seq_len`.
        pack_seq_len: Maximum token capacity per packed bin.

    Returns:
        List of `PackedBin` objects containing whole `PackedSegment`s with zero splitting.
    """
    if pack_seq_len < 2:
        raise ValueError(f"pack_seq_len must be >= 2, got {pack_seq_len}")
    if not encoded_items:
        return []

    for orig_idx, ids, cm in encoded_items:
        if len(ids) != len(cm):
            raise ValueError(f"Item {orig_idx}: ids length {len(ids)} != comp_mask length {len(cm)}")
        if len(ids) > pack_seq_len:
            raise ValueError(
                f"Item {orig_idx} has length {len(ids)} > pack_seq_len={pack_seq_len}; "
                "encode items with max_length <= pack_seq_len first."
            )

    # Sort descending by token length, breaking ties deterministically by orig_idx.
    ordered = sorted(encoded_items, key=lambda item: (-len(item[1]), item[0]))
    bins: list[PackedBin] = []

    for orig_idx, ids, cm in ordered:
        seq_len = len(ids)
        best_bin_idx: int | None = None
        best_slack: int | None = None
        for b_idx, b in enumerate(bins):
            rem = b.remaining
            if rem >= seq_len:
                slack = rem - seq_len
                if best_slack is None or slack < best_slack:
                    best_slack = slack
                    best_bin_idx = b_idx
                    if slack == 0:
                        break
        if best_bin_idx is None:
            target_bin = PackedBin(capacity=pack_seq_len, segments=[], used_tokens=0)
            bins.append(target_bin)
        else:
            target_bin = bins[best_bin_idx]

        seg = PackedSegment(
            orig_idx=int(orig_idx),
            offset=target_bin.used_tokens,
            length=seq_len,
            ids=ids,
            comp_mask=cm,
        )
        target_bin.segments.append(seg)
        target_bin.used_tokens += seq_len

    return bins


def build_block_diagonal_causal_mask(
    protocol_ids: torch.Tensor,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build a 4D additive block-diagonal causal mask `(B, 1, S, S)` from `protocol_ids` `(B, S)`.

    Tokens with `protocol_ids[b, q] >= 0` attend iff `protocol_ids[b, k] == protocol_ids[b, q]`
    and `k <= q` (strictly lower-triangular within the same packed protocol, `0.0` cross-protocol
    and `0.0` pad leakage). Padding queries (`protocol_ids[b, q] < 0`) attend only to their own
    diagonal (`k == q`) so `softmax` remains finite without NaN gradients.
    """
    if protocol_ids.ndim != 2:
        raise ValueError(f"protocol_ids must be 2D (B, S), got shape {tuple(protocol_ids.shape)}")
    bsz, seq_len = protocol_ids.shape
    device = protocol_ids.device
    idx = torch.arange(seq_len, device=device)
    causal = idx.unsqueeze(1) >= idx.unsqueeze(0)  # [S, S]: query q >= key k
    same_proto = (protocol_ids.unsqueeze(2) == protocol_ids.unsqueeze(1)) & (
        protocol_ids.unsqueeze(2) >= 0
    )  # [B, S, S]
    diag = torch.eye(seq_len, dtype=torch.bool, device=device).unsqueeze(0)
    allowed = (same_proto & causal.unsqueeze(0)) | diag  # [B, S, S]
    min_val = torch.finfo(dtype).min
    zero_t = torch.zeros((), dtype=dtype, device=device)
    neg_inf_t = torch.tensor(min_val, dtype=dtype, device=device)
    return torch.where(allowed.unsqueeze(1), zero_t, neg_inf_t)


def cross_protocol_attention_leakage(
    attn_weights: torch.Tensor,
    protocol_ids: torch.Tensor,
) -> float:
    """Max post-softmax attention probability leaking across protocol boundaries or into pad/future.

    Args:
        attn_weights: Post-softmax attention tensor `(B, H, S, S)`.
        protocol_ids: Segment index tensor `(B, S)` (`>= 0` for valid protocol tokens, `< 0` for pad).
    """
    if attn_weights.ndim != 4:
        raise ValueError(f"attn_weights must be 4D (B, H, S, S), got {tuple(attn_weights.shape)}")
    bsz, _, seq_len, _ = attn_weights.shape
    if protocol_ids.shape != (bsz, seq_len):
        raise ValueError(
            f"protocol_ids shape {tuple(protocol_ids.shape)} does not match ({bsz}, {seq_len})"
        )
    device = attn_weights.device
    idx = torch.arange(seq_len, device=device)
    causal = idx.unsqueeze(1) >= idx.unsqueeze(0)
    valid_query = protocol_ids >= 0  # [B, S]
    same_proto = protocol_ids.unsqueeze(2) == protocol_ids.unsqueeze(1)
    forbidden = valid_query.unsqueeze(2) & (~(same_proto & causal.unsqueeze(0)))  # [B, S, S]
    if not bool(forbidden.any()):
        return 0.0
    expanded = forbidden.unsqueeze(1).expand_as(attn_weights)
    return float(attn_weights[expanded].abs().max().item())


def shifted_protocol_completion_mask(
    completion_mask: torch.Tensor,
    protocol_ids: torch.Tensor,
) -> torch.Tensor:
    """Shifted mask `[B, S-1]` for `logits[:, :-1]` predicting `input_ids[:, 1:]`.

    A shifted position `t` is supervised iff:
      1. `completion_mask[:, t + 1] > 0` (the target token is a completion token),
      2. `protocol_ids[:, t] == protocol_ids[:, t + 1]` (predictor and target belong to the SAME protocol),
      3. `protocol_ids[:, t + 1] >= 0` (not padding).
    """
    same_proto = (protocol_ids[:, :-1] == protocol_ids[:, 1:]) & (protocol_ids[:, 1:] >= 0)
    return (completion_mask[:, 1:] > 0).to(dtype=torch.float32) * same_proto.to(dtype=torch.float32)


def count_example_completion_tokens(comp_mask: list[int]) -> int:
    """Exact number of supervised shifted completion tokens for a standalone encoded example."""
    if len(comp_mask) <= 1:
        return 0
    return int(sum(1 for x in comp_mask[1:] if x > 0))


def _collate_padded_chunk(
    chunk: list[tuple[int, list[int], list[int]]],
    *,
    pad_id: int,
    fixed_width: int | None,
    device: str | torch.device,
) -> tuple[dict[str, Any], int, int, int]:
    max_item = max(len(ids) for _, ids, _ in chunk)
    width = max(max_item, int(fixed_width)) if fixed_width is not None else max_item
    input_ids, attn_2d, comp_m, proto_ids, global_ids = [], [], [], [], []
    active_tok = 0
    comp_tok = 0
    for local_idx, (orig_idx, ids, cm) in enumerate(chunk):
        pad_n = width - len(ids)
        active_tok += len(ids)
        comp_tok += count_example_completion_tokens(cm)
        input_ids.append(ids + [pad_id] * pad_n)
        attn_2d.append([1] * len(ids) + [0] * pad_n)
        comp_m.append(cm + [0] * pad_n)
        proto_ids.append([local_idx] * len(ids) + [-1] * pad_n)
        global_ids.append([orig_idx] * len(ids) + [-1] * pad_n)

    batch = {
        "input_ids": torch.tensor(input_ids, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(attn_2d, dtype=torch.long, device=device),
        "position_ids": None,
        "completion_mask": torch.tensor(comp_m, dtype=torch.float32, device=device),
        "protocol_ids": torch.tensor(proto_ids, dtype=torch.long, device=device),
        "global_protocol_ids": torch.tensor(global_ids, dtype=torch.long, device=device),
    }
    cap_tok = len(chunk) * width
    return batch, cap_tok, active_tok, comp_tok


def _collate_packed_bins(
    bins: list[PackedBin],
    *,
    pad_id: int,
    block_mask: bool,
    pad_to_capacity: bool,
    device: str | torch.device,
    mask_dtype: torch.dtype,
) -> tuple[dict[str, Any], int, int, int]:
    width = max(b.capacity for b in bins) if pad_to_capacity else max(b.used_tokens for b in bins)
    input_ids, comp_m, pos_ids, proto_ids, global_ids, attn_2d = [], [], [], [], [], []
    active_tok = 0
    comp_tok = 0

    for b in bins:
        row_ids: list[int] = []
        row_cm: list[int] = []
        row_pos: list[int] = []
        row_proto: list[int] = []
        row_global: list[int] = []
        for local_seg_idx, seg in enumerate(b.segments):
            row_ids.extend(seg.ids)
            row_cm.extend(seg.comp_mask)
            if block_mask:
                row_pos.extend(range(seg.length))
            row_proto.extend([local_seg_idx] * seg.length)
            row_global.extend([seg.orig_idx] * seg.length)
            active_tok += seg.length
            comp_tok += count_example_completion_tokens(seg.comp_mask)

        if not block_mask:
            row_pos = list(range(len(row_ids)))
        pad_n = width - len(row_ids)
        input_ids.append(row_ids + [pad_id] * pad_n)
        comp_m.append(row_cm + [0] * pad_n)
        pos_ids.append(row_pos + ([0] * pad_n if block_mask else list(range(len(row_ids), width))))
        proto_ids.append(row_proto + [-1] * pad_n)
        global_ids.append(row_global + [-1] * pad_n)
        attn_2d.append([1] * len(row_ids) + [0] * pad_n)

    proto_t = torch.tensor(proto_ids, dtype=torch.long, device=device)
    if block_mask:
        attn_t = build_block_diagonal_causal_mask(proto_t, dtype=mask_dtype)
    else:
        attn_t = torch.tensor(attn_2d, dtype=torch.long, device=device)

    batch = {
        "input_ids": torch.tensor(input_ids, dtype=torch.long, device=device),
        "attention_mask": attn_t,
        "position_ids": torch.tensor(pos_ids, dtype=torch.long, device=device),
        "completion_mask": torch.tensor(comp_m, dtype=torch.float32, device=device),
        "protocol_ids": proto_t,
        "global_protocol_ids": torch.tensor(global_ids, dtype=torch.long, device=device),
    }
    cap_tok = len(bins) * width
    return batch, cap_tok, active_tok, comp_tok


def build_step_batches(
    tokenizer: Any,
    raw_examples: list[dict[str, Any]],
    *,
    mode: str,
    max_seq_len: int = 1024,
    pack_seq_len: int = 2048,
    micro_batch_size: int = 8,
    max_bins_per_micro_batch: int = 4,
    pad_to_pack_seq_len: bool = False,
    device: str | torch.device = "cpu",
    mask_dtype: torch.dtype = torch.float32,
) -> tuple[list[dict[str, Any]], BatchPackingStats, int, int]:
    """Encode and collate one optimizer step's examples under any of the 5 modes.

    Returns:
        `(micro_batches, stats, total_completion_tokens, valid_protocol_count)`
    """
    if mode not in PACKING_MODES:
        raise ValueError(f"Unknown packing mode {mode!r}; expected one of {PACKING_MODES}")
    if not raw_examples:
        raise ValueError("build_step_batches requires at least one example")

    use_step_trunc = mode in ("protocol_pack_tok_norm", "protocol_pack_seq_norm")
    item_cap = min(max_seq_len, pack_seq_len) if "pack" in mode or "concat" in mode else max_seq_len
    encoded: list[tuple[int, list[int], list[int]]] = []
    for idx, ex in enumerate(raw_examples):
        ids, cm = encode_protocol_example(
            tokenizer,
            str(ex["prompt"]),
            str(ex["completion"]),
            item_cap,
            step_boundary_truncate=use_step_trunc,
        )
        encoded.append((idx, ids, cm))

    return build_step_batches_from_encoded(
        tokenizer,
        encoded,
        mode=mode,
        max_seq_len=max_seq_len,
        pack_seq_len=pack_seq_len,
        micro_batch_size=micro_batch_size,
        max_bins_per_micro_batch=max_bins_per_micro_batch,
        pad_to_pack_seq_len=pad_to_pack_seq_len,
        device=device,
        mask_dtype=mask_dtype,
    )


def build_step_batches_from_encoded(
    tokenizer: Any,
    encoded: list[tuple[int, list[int], list[int]]],
    *,
    mode: str,
    max_seq_len: int = 1024,
    pack_seq_len: int = 2048,
    micro_batch_size: int = 8,
    max_bins_per_micro_batch: int = 4,
    pad_to_pack_seq_len: bool = False,
    device: str | torch.device = "cpu",
    mask_dtype: torch.dtype = torch.float32,
) -> tuple[list[dict[str, Any]], BatchPackingStats, int, int]:
    """Build step micro-batches from pre-encoded `(orig_idx, ids, comp_mask)` tuples."""
    if mode not in PACKING_MODES:
        raise ValueError(f"Unknown packing mode {mode!r}; expected one of {PACKING_MODES}")
    pad_id = _pad_token_id(tokenizer)
    mbs = max(1, int(micro_batch_size))
    total_comp_tokens = sum(count_example_completion_tokens(cm) for _, _, cm in encoded)
    valid_protocols = sum(1 for _, _, cm in encoded if count_example_completion_tokens(cm) > 0)

    stats = BatchPackingStats(mode=mode, n_protocols=len(encoded))
    batches: list[dict[str, Any]] = []

    if mode in ("naive_global_pad", "naive_dynamic_pad"):
        fixed_w = int(max_seq_len) if mode == "naive_global_pad" else None
        for start in range(0, len(encoded), mbs):
            chunk = encoded[start : start + mbs]
            b_dict, cap_t, act_t, comp_t = _collate_padded_chunk(
                chunk, pad_id=pad_id, fixed_width=fixed_w, device=device
            )
            batches.append(b_dict)
            stats.n_bins += len(chunk)
            stats.n_micro_batches += 1
            stats.total_capacity_tokens += cap_t
            stats.active_tokens += act_t
            stats.completion_tokens += comp_t
        stats.pad_tokens = stats.total_capacity_tokens - stats.active_tokens
        return batches, stats, total_comp_tokens, valid_protocols

    bins = obfd_pack_sequences(encoded, pack_seq_len=int(pack_seq_len))
    block_mask = mode in ("protocol_pack_tok_norm", "protocol_pack_seq_norm")
    bin_mbs = max(1, int(max_bins_per_micro_batch))
    for start in range(0, len(bins), bin_mbs):
        sub_bins = bins[start : start + bin_mbs]
        b_dict, cap_t, act_t, comp_t = _collate_packed_bins(
            sub_bins,
            pad_id=pad_id,
            block_mask=block_mask,
            pad_to_capacity=pad_to_pack_seq_len,
            device=device,
            mask_dtype=mask_dtype,
        )
        batches.append(b_dict)
        stats.n_bins += len(sub_bins)
        stats.n_micro_batches += 1
        stats.total_capacity_tokens += cap_t
        stats.active_tokens += act_t
        stats.completion_tokens += comp_t

    stats.pad_tokens = stats.total_capacity_tokens - stats.active_tokens
    return batches, stats, total_comp_tokens, valid_protocols


def forward_model_batch(
    model: torch.nn.Module,
    batch: dict[str, Any],
    *,
    output_attentions: bool = False,
):
    """Forward `model` on a padded or 4D-packed batch, passing `position_ids` when present."""
    kwargs: dict[str, Any] = {
        "input_ids": batch["input_ids"],
        "attention_mask": batch["attention_mask"],
    }
    if batch.get("position_ids") is not None:
        kwargs["position_ids"] = batch["position_ids"]
    if output_attentions:
        kwargs["output_attentions"] = True
    return model(**kwargs)


def _memory_efficient_token_logprobs(logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    """Compute shifted token log-probs `[B, S-1]` in chunks along `B*(S-1)` to avoid multi-GiB vocab copies."""
    shifted = logits[:, :-1, :]
    target = input_ids[:, 1:]
    bsz, t_m1, vocab = shifted.shape
    if vocab <= 4096:
        logp = torch.nn.functional.log_softmax(shifted, dim=-1)
        return logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)

    flat_t = target.reshape(-1)
    n_tok = bsz * t_m1
    chunk_rows = max(1, 1024 // max(t_m1, 1))
    if bsz <= chunk_rows and t_m1 <= 1024:
        nll = torch.nn.functional.cross_entropy(
            shifted.reshape(-1, vocab), flat_t, reduction="none"
        )
        return (-nll).view(bsz, t_m1)

    row_chunks: list[torch.Tensor] = []
    for r0 in range(0, bsz, chunk_rows):
        r1 = min(bsz, r0 + chunk_rows)
        sub_s = shifted[r0:r1]
        sub_t = target[r0:r1]
        # Slice along sequence dimension in 512-token blocks when S > 1024 (e.g. pack_seq_len=2048)
        seq_parts: list[torch.Tensor] = []
        for s0 in range(0, t_m1, 512):
            s1 = min(t_m1, s0 + 512)
            ce = torch.nn.functional.cross_entropy(
                sub_s[:, s0:s1, :].reshape(-1, vocab),
                sub_t[:, s0:s1].reshape(-1),
                reduction="none",
            )
            seq_parts.append((-ce).view(r1 - r0, s1 - s0))
        row_chunks.append(torch.cat(seq_parts, dim=1))
    out = torch.cat(row_chunks, dim=0)
    assert out.numel() == n_tok
    return out


def packed_sft_loss(
    logits: torch.Tensor,
    batch: dict[str, Any],
    *,
    seq_norm: bool = False,
    step_total_completion_tokens: int | None = None,
    step_valid_protocols: int | None = None,
) -> torch.Tensor:
    """Compute exact token-normalized (`tok_norm`) or protocol-normalized (`seq_norm`) completion NLL.

    When `step_total_completion_tokens` / `step_valid_protocols` are passed across multiple
    micro-batches of an optimizer step, summing `loss.backward()` across micro-batches yields
    the exact full-step gradient without micro-batch size bias.
    """
    nll = -_memory_efficient_token_logprobs(logits, batch["input_ids"])  # [B, S-1]
    mask = shifted_protocol_completion_mask(
        batch["completion_mask"], batch["protocol_ids"]
    ).to(nll.dtype)

    if not seq_norm:
        denom = (
            float(max(step_total_completion_tokens, 1))
            if step_total_completion_tokens is not None
            else mask.sum().clamp(min=1.0)
        )
        return (nll * mask).sum() / denom

    global_ids = batch["global_protocol_ids"][:, 1:]  # [B, S-1]
    same_proto = (batch["protocol_ids"][:, :-1] == batch["protocol_ids"][:, 1:]) & (
        global_ids >= 0
    )
    active = (mask > 0) & same_proto
    if not bool(active.any()):
        return nll.sum() * 0.0

    max_gid = int(global_ids[active].max().item()) + 1
    flat_gids = global_ids[active]
    flat_nll = nll[active]
    proto_sum = torch.zeros(max_gid, dtype=nll.dtype, device=nll.device)
    proto_cnt = torch.zeros(max_gid, dtype=nll.dtype, device=nll.device)
    proto_sum.scatter_add_(0, flat_gids, flat_nll)
    proto_cnt.scatter_add_(0, flat_gids, torch.ones_like(flat_nll))

    present = proto_cnt > 0
    per_proto_mean = proto_sum[present] / proto_cnt[present]
    denom_proto = (
        float(max(step_valid_protocols, 1))
        if step_valid_protocols is not None
        else float(int(present.sum().item()))
    )
    return per_proto_mean.sum() / denom_proto


def sequence_logprobs_from_batch(
    logits: torch.Tensor,
    batch: dict[str, Any],
    *,
    n_total_sequences: int,
    average_logprobs: bool = False,
) -> torch.Tensor:
    """Scatter-sum (or length-normalize) completion log-probs per `global_protocol_ids` in `0..n-1`."""
    lp = _memory_efficient_token_logprobs(logits, batch["input_ids"])  # [B, S-1]
    mask = shifted_protocol_completion_mask(
        batch["completion_mask"], batch["protocol_ids"]
    ).to(lp.dtype)
    global_ids = batch["global_protocol_ids"][:, 1:]
    active = (mask > 0) & (global_ids >= 0)

    seq_sum = torch.zeros(n_total_sequences, dtype=lp.dtype, device=lp.device)
    seq_cnt = torch.zeros(n_total_sequences, dtype=lp.dtype, device=lp.device)
    if bool(active.any()):
        gids = global_ids[active]
        vals = lp[active]
        seq_sum.scatter_add_(0, gids, vals)
        seq_cnt.scatter_add_(0, gids, torch.ones_like(vals))

    if not average_logprobs:
        return seq_sum
    return seq_sum / seq_cnt.clamp(min=1.0)


def _canonical_dpo_mode(mode: str, average_logprobs: bool | None) -> tuple[str, bool]:
    if mode not in DPO_PACKING_MODES:
        raise ValueError(f"Unknown DPO packing mode {mode!r}; expected one of {DPO_PACKING_MODES}")
    if mode == "protocol_pack_dpo":
        return "protocol_pack_tok_norm", bool(average_logprobs) if average_logprobs is not None else False
    if mode == "protocol_pack_seq_norm":
        return "protocol_pack_seq_norm", True if average_logprobs is None else bool(average_logprobs)
    return mode, bool(average_logprobs) if average_logprobs is not None else False


def build_dpo_step_batches(
    tokenizer: Any,
    batch_pairs: list[dict[str, Any]],
    *,
    mode: str = "protocol_pack_dpo",
    average_logprobs: bool | None = None,
    max_seq_len: int = 1024,
    pack_seq_len: int = 2048,
    micro_batch_size: int = 8,
    max_bins_per_micro_batch: int = 4,
    device: str | torch.device = "cpu",
    mask_dtype: torch.dtype = torch.float32,
) -> tuple[list[dict[str, Any]], BatchPackingStats, bool]:
    """Encode `N` DPO preference pairs as `2N` sequences (`chosen_i = 2i`, `rejected_i = 2i+1`)."""
    base_mode, avg_lp = _canonical_dpo_mode(mode, average_logprobs)
    interleaved: list[dict[str, Any]] = []
    for p in batch_pairs:
        interleaved.append({"prompt": p["prompt"], "completion": p["chosen"]})
        interleaved.append({"prompt": p["prompt"], "completion": p["rejected"]})
    batches, stats, _, _ = build_step_batches(
        tokenizer,
        interleaved,
        mode=base_mode,
        max_seq_len=max_seq_len,
        pack_seq_len=pack_seq_len,
        micro_batch_size=micro_batch_size,
        max_bins_per_micro_batch=max_bins_per_micro_batch,
        device=device,
        mask_dtype=mask_dtype,
    )
    stats.mode = mode
    return batches, stats, avg_lp


def packed_dpo_pair_logprobs(
    model: torch.nn.Module,
    batches: list[dict[str, Any]],
    *,
    n_pairs: int,
    average_logprobs: bool = False,
    frozen: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(logp_chosen, logp_rejected)` of shape `[n_pairs]` across packed or padded batches."""
    n_seq = 2 * int(n_pairs)
    dev = model_device(model)
    was_training = model.training
    if frozen:
        model.eval()

    try:
        if frozen:
            acc_dtype = torch.float64 if model_compute_dtype(model) == torch.float64 else torch.float32
            with torch.no_grad():
                acc = torch.zeros(n_seq, dtype=acc_dtype, device=dev)
                for b in batches:
                    out = forward_model_batch(model, b)
                    acc = acc + sequence_logprobs_from_batch(
                        out.logits, b, n_total_sequences=n_seq, average_logprobs=average_logprobs
                    ).to(acc_dtype)
                return acc[0::2].detach(), acc[1::2].detach()

        pieces: list[torch.Tensor] = []
        for b in batches:
            out = forward_model_batch(model, b)
            pieces.append(
                sequence_logprobs_from_batch(
                    out.logits, b, n_total_sequences=n_seq, average_logprobs=average_logprobs
                )
            )
        total = pieces[0] if len(pieces) == 1 else torch.stack(pieces, dim=0).sum(dim=0)
        return total[0::2], total[1::2]
    finally:
        if frozen and was_training:
            model.train()


@torch.no_grad()
def evaluate_completion_nll(
    model: torch.nn.Module,
    tokenizer: Any,
    examples: list[dict[str, Any]],
    *,
    max_seq_len: int = 1024,
    pack_seq_len: int = 2048,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Fast, exact completion NLL evaluation using 4D block-diagonal packing (`0.0` cross-item leakage)."""
    if not examples:
        return {"token_nll": 0.0, "seq_nll": 0.0, "n_examples": 0, "completion_tokens": 0}
    was_training = model.training
    model.eval()
    dev = model_device(model)
    m_dtype = model_compute_dtype(model)

    total_tok_nll = 0.0
    total_tok_cnt = 0
    total_seq_nll = 0.0
    total_seq_cnt = 0

    try:
        for start in range(0, len(examples), max(1, batch_size)):
            chunk = examples[start : start + max(1, batch_size)]
            batches, _, step_toks, step_protos = build_step_batches(
                tokenizer,
                chunk,
                mode="protocol_pack_tok_norm",
                max_seq_len=max_seq_len,
                pack_seq_len=pack_seq_len,
                max_bins_per_micro_batch=2,
                device=dev,
                mask_dtype=m_dtype,
            )
            for b in batches:
                out = forward_model_batch(model, b)
                tok_loss = packed_sft_loss(
                    out.logits.float(),
                    b,
                    seq_norm=False,
                    step_total_completion_tokens=step_toks,
                )
                seq_loss = packed_sft_loss(
                    out.logits.float(),
                    b,
                    seq_norm=True,
                    step_valid_protocols=step_protos,
                )
                total_tok_nll += float(tok_loss.item()) * float(max(step_toks, 1))
                total_seq_nll += float(seq_loss.item()) * float(max(step_protos, 1))
            total_tok_cnt += step_toks
            total_seq_cnt += step_protos
    finally:
        if was_training:
            model.train()

    return {
        "token_nll": round(total_tok_nll / max(total_tok_cnt, 1), 6),
        "seq_nll": round(total_seq_nll / max(total_seq_cnt, 1), 6),
        "n_examples": int(len(examples)),
        "completion_tokens": int(total_tok_cnt),
    }


def train_sft_packed(
    examples: list[dict[str, Any]],
    *,
    mode: str = "protocol_pack_seq_norm",
    epochs: float | None = 3.0,
    steps: int | None = None,
    time_budget_sec: float | None = None,
    examples_per_step: int = 16,
    micro_batch_size: int = 4,
    max_bins_per_micro_batch: int = 2,
    max_seq_len: int = 1024,
    pack_seq_len: int = 2048,
    lr: float = 1e-4,
    weight_decay: float = 0.01,
    max_grad_norm: float = 1.0,
    use_lora: bool = False,
    lora_r: int | None = None,
    lora_alpha: int | None = None,
    seed: int = 0,
    model: torch.nn.Module | None = None,
    tokenizer: Any = None,
    log_every: int = 10,
) -> dict[str, Any]:
    """Train SFT under any of the 5 padding / protocol-packing modes (Iso-Epoch or Iso-Wall-Clock).

    Every mode consumes the exact same seeded epoch permutation (`examples_per_step` protocols per
    optimizer step) so `protocol_pack_tok_norm` vs `naive_dynamic_pad` / `naive_global_pad` holds
    effective batch size, learning rate, and data order 100% invariant.
    """
    if mode not in PACKING_MODES:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {PACKING_MODES}")
    if not examples:
        raise ValueError("train_sft_packed requires at least one example")

    torch.manual_seed(seed)
    if model is None or tokenizer is None:
        from posttrain.tiny import build_tiny_lm

        model, tokenizer = build_tiny_lm(
            seed=seed, n_positions=max(max_seq_len, pack_seq_len)
        )
    model = maybe_lora(model, use_lora, r=lora_r, lora_alpha=lora_alpha)
    model.train()
    dev = model_device(model)
    m_dtype = model_compute_dtype(model)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    n_ex = len(examples)
    ex_per_step = max(1, min(int(examples_per_step), n_ex))
    use_step_trunc = mode in ("protocol_pack_tok_norm", "protocol_pack_seq_norm")
    seq_norm = mode == "protocol_pack_seq_norm"
    item_cap = min(max_seq_len, pack_seq_len) if ("pack" in mode or "concat" in mode) else max_seq_len

    # Pre-encode examples once so tokenization is identical and deterministic.
    pre_encoded: list[tuple[list[int], list[int]]] = [
        encode_protocol_example(
            tokenizer,
            str(ex["prompt"]),
            str(ex["completion"]),
            item_cap,
            step_boundary_truncate=use_step_trunc,
        )
        for ex in examples
    ]

    if steps is not None:
        max_steps = max(1, int(steps))
    elif time_budget_sec is not None and epochs is None:
        max_steps = 1_000_000
    else:
        ep = 3.0 if epochs is None else float(epochs)
        total_target_examples = max(1, int(round(ep * n_ex)))
        max_steps = max(1, (total_target_examples + ex_per_step - 1) // ex_per_step)
        if time_budget_sec is not None:
            # Under Iso-Wall-Clock, allow training beyond `epochs` until `time_budget_sec` elapses.
            max_steps = max(max_steps, 1_000_000)

    epoch_orders: dict[int, list[int]] = {}

    def _idx_at(pos: int) -> int:
        ep_idx, rem = divmod(pos, n_ex)
        if ep_idx not in epoch_orders:
            order = list(range(n_ex))
            random.Random(f"sft_pack:{seed}:{ep_idx}").shuffle(order)
            epoch_orders[ep_idx] = order
        return epoch_orders[ep_idx][rem]

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)

    agg_stats = BatchPackingStats(mode=mode)
    losses: list[float] = []
    grad_norms: list[float] = []
    examples_seen = 0
    step = 0
    t_start = time.perf_counter()

    while step < max_steps:
        if time_budget_sec is not None and step > 0:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            if (time.perf_counter() - t_start) >= float(time_budget_sec):
                break

        # Under strict Iso-Epoch (`time_budget_sec is None` and `steps is None`), cap final step to exact epoch size.
        if time_budget_sec is None and steps is None and epochs is not None:
            target_total = max(1, int(round(float(epochs) * n_ex)))
            cur_bs = min(ex_per_step, target_total - examples_seen)
            if cur_bs <= 0:
                break
        else:
            cur_bs = ex_per_step

        step_encoded = [
            (local_i, pre_encoded[_idx_at(examples_seen + local_i)][0], pre_encoded[_idx_at(examples_seen + local_i)][1])
            for local_i in range(cur_bs)
        ]
        batches, step_stats, step_toks, step_protos = build_step_batches_from_encoded(
            tokenizer,
            step_encoded,
            mode=mode,
            max_seq_len=max_seq_len,
            pack_seq_len=pack_seq_len,
            micro_batch_size=micro_batch_size,
            max_bins_per_micro_batch=max_bins_per_micro_batch,
            device=dev,
            mask_dtype=m_dtype,
        )

        opt.zero_grad(set_to_none=True)
        step_loss_val = 0.0
        for b in batches:
            out = forward_model_batch(model, b)
            mb_loss = packed_sft_loss(
                out.logits,
                b,
                seq_norm=seq_norm,
                step_total_completion_tokens=step_toks,
                step_valid_protocols=step_protos,
            )
            if not torch.isfinite(mb_loss):
                raise RuntimeError(f"Non-finite SFT loss in mode={mode!r} at step={step}: {mb_loss}")
            mb_loss.backward()
            step_loss_val += float(mb_loss.detach().item())

        if max_grad_norm > 0:
            g_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm).item())
        else:
            g_norm = grad_norm(trainable_params)
        opt.step()

        agg_stats.merge(step_stats)
        losses.append(step_loss_val)
        grad_norms.append(g_norm)
        examples_seen += cur_bs
        step += 1

        if log_every > 0 and (step == 1 or step % log_every == 0):
            elapsed_now = max(time.perf_counter() - t_start, 1e-6)
            print(
                f"[sft:{mode}] step={step} ex={examples_seen} loss={step_loss_val:.4f} "
                f"pad_waste={agg_stats.pad_waste_pct:.1f}% tok/s={agg_stats.active_tokens / elapsed_now:.0f}",
                flush=True,
            )

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    wall_sec = max(time.perf_counter() - t_start, 1e-6)
    peak_vram_gib = (
        round(float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 3), 4)
        if dev.type == "cuda"
        else 0.0
    )
    n_train, n_total = trainable_count(model)
    return {
        "mode": mode,
        "status": "ran",
        "steps_completed": int(step),
        "examples_seen": int(examples_seen),
        "epochs_completed": round(float(examples_seen) / max(float(n_ex), 1.0), 4),
        "wall_time_sec": round(wall_sec, 4),
        "active_tokens_per_sec": round(float(agg_stats.active_tokens) / wall_sec, 2),
        "completion_tokens_per_sec": round(float(agg_stats.completion_tokens) / wall_sec, 2),
        "capacity_tokens_per_sec": round(float(agg_stats.total_capacity_tokens) / wall_sec, 2),
        "examples_per_sec": round(float(examples_seen) / wall_sec, 3),
        "peak_vram_gib": peak_vram_gib,
        "packing_stats": agg_stats.to_dict(),
        "first_loss": round(losses[0], 6) if losses else 0.0,
        "final_loss": round(losses[-1], 6) if losses else 0.0,
        "mean_last5_loss": round(sum(losses[-5:]) / max(len(losses[-5:]), 1), 6) if losses else 0.0,
        "loss_curve": [round(x, 6) for x in losses],
        "grad_norm_mean": round(sum(grad_norms) / max(len(grad_norms), 1), 6) if grad_norms else 0.0,
        "trainable": int(n_train),
        "n_parameters": int(n_total),
        "model": model,
        "tokenizer": tokenizer,
        "optimizer": opt,
    }


def train_dpo_packed(
    pairs: list[dict[str, Any]],
    *,
    mode: str = "protocol_pack_dpo",
    beta: float = DEFAULT_KL_COEF["dpo"],
    average_logprobs: bool | None = None,
    epochs: float | None = 2.0,
    steps: int | None = None,
    time_budget_sec: float | None = None,
    pairs_per_step: int = 8,
    micro_batch_size: int = 4,
    max_bins_per_micro_batch: int = 2,
    max_seq_len: int = 1024,
    pack_seq_len: int = 2048,
    lr: float = 5e-5,
    weight_decay: float = 0.01,
    max_grad_norm: float = 1.0,
    seed: int = 0,
    model: torch.nn.Module | None = None,
    tokenizer: Any = None,
    reference: torch.nn.Module | None = None,
    log_every: int = 10,
) -> dict[str, Any]:
    """Train DPO under any of the padding / 4D protocol-packing modes against a frozen reference."""
    warn_if_kl_disabled(beta, "dpo")
    if mode not in DPO_PACKING_MODES:
        raise ValueError(f"Unknown DPO mode {mode!r}; expected one of {DPO_PACKING_MODES}")
    if not pairs:
        raise ValueError("train_dpo_packed requires at least one preference pair")

    torch.manual_seed(seed)
    if model is None or tokenizer is None:
        from posttrain.tiny import build_tiny_lm

        model, tokenizer = build_tiny_lm(
            seed=seed, n_positions=max(max_seq_len, pack_seq_len)
        )
    if reference is None:
        reference = clone_frozen(model)
    ref_before = snapshot_state(reference)

    model.train()
    dev = model_device(model)
    m_dtype = model_compute_dtype(model)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    base_mode, avg_lp = _canonical_dpo_mode(mode, average_logprobs)
    n_pairs = len(pairs)
    pps = max(1, min(int(pairs_per_step), n_pairs))

    if steps is not None:
        max_steps = max(1, int(steps))
    elif time_budget_sec is not None and epochs is None:
        max_steps = 1_000_000
    else:
        ep = 2.0 if epochs is None else float(epochs)
        target_pairs = max(1, int(round(ep * n_pairs)))
        max_steps = max(1, (target_pairs + pps - 1) // pps)
        if time_budget_sec is not None:
            max_steps = max(max_steps, 1_000_000)

    probe_pairs = pairs[: min(8, len(pairs))]
    probe_batches, _, _ = build_dpo_step_batches(
        tokenizer,
        probe_pairs,
        mode="protocol_pack_dpo",
        average_logprobs=avg_lp,
        max_seq_len=max_seq_len,
        pack_seq_len=pack_seq_len,
        device=dev,
        mask_dtype=m_dtype,
    )
    probe_c_start, probe_r_start = packed_dpo_pair_logprobs(
        model, probe_batches, n_pairs=len(probe_pairs), average_logprobs=avg_lp, frozen=True
    )
    first_chosen = float(probe_c_start.mean().item())
    first_rejected = float(probe_r_start.mean().item())

    epoch_orders: dict[int, list[int]] = {}

    def _idx_at(pos: int) -> int:
        ep_idx, rem = divmod(pos, n_pairs)
        if ep_idx not in epoch_orders:
            order = list(range(n_pairs))
            random.Random(f"dpo_pack:{seed}:{ep_idx}").shuffle(order)
            epoch_orders[ep_idx] = order
        return epoch_orders[ep_idx][rem]

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)

    agg_stats = BatchPackingStats(mode=mode)
    losses: list[float] = []
    margins: list[float] = []
    accs: list[float] = []
    pairs_seen = 0
    step = 0
    t_start = time.perf_counter()

    while step < max_steps:
        if time_budget_sec is not None and step > 0:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            if (time.perf_counter() - t_start) >= float(time_budget_sec):
                break

        if time_budget_sec is None and steps is None and epochs is not None:
            target_total = max(1, int(round(float(epochs) * n_pairs)))
            cur_pps = min(pps, target_total - pairs_seen)
            if cur_pps <= 0:
                break
        else:
            cur_pps = pps

        step_pairs = [pairs[_idx_at(pairs_seen + i)] for i in range(cur_pps)]
        batches, step_stats, _ = build_dpo_step_batches(
            tokenizer,
            step_pairs,
            mode=base_mode,
            average_logprobs=avg_lp,
            max_seq_len=max_seq_len,
            pack_seq_len=pack_seq_len,
            micro_batch_size=micro_batch_size,
            max_bins_per_micro_batch=max_bins_per_micro_batch,
            device=dev,
            mask_dtype=m_dtype,
        )
        step_stats.mode = mode

        ref_c, ref_r = packed_dpo_pair_logprobs(
            reference, batches, n_pairs=cur_pps, average_logprobs=avg_lp, frozen=True
        )
        opt.zero_grad(set_to_none=True)
        if len(batches) <= 1:
            logp_c, logp_r = packed_dpo_pair_logprobs(
                model, batches, n_pairs=cur_pps, average_logprobs=avg_lp, frozen=False
            )
            loss, dpo_stats = dpo_loss(logp_c, logp_r, ref_c, ref_r, beta=beta)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite DPO loss in mode={mode!r} at step={step}: {loss}")
            loss.backward()
            loss_scalar = float(loss.detach().item())
        else:
            # Exact two-stage micro-batched chain rule so multi-micro-batch DPO holds only 1 micro-batch graph in VRAM!
            det_c, det_r = packed_dpo_pair_logprobs(
                model, batches, n_pairs=cur_pps, average_logprobs=avg_lp, frozen=True
            )
            n_seq = 2 * cur_pps
            seq_leaf = torch.empty(n_seq, dtype=det_c.dtype, device=dev)
            seq_leaf[0::2] = det_c
            seq_leaf[1::2] = det_r
            seq_leaf.requires_grad_(True)
            loss_det, dpo_stats = dpo_loss(seq_leaf[0::2], seq_leaf[1::2], ref_c, ref_r, beta=beta)
            if not torch.isfinite(loss_det):
                raise RuntimeError(f"Non-finite DPO loss in mode={mode!r} at step={step}: {loss_det}")
            grad_seq = torch.autograd.grad(loss_det, seq_leaf)[0].detach()
            loss_scalar = float(loss_det.detach().item())
            for b in batches:
                out_b = forward_model_batch(model, b)
                seq_b = sequence_logprobs_from_batch(
                    out_b.logits, b, n_total_sequences=n_seq, average_logprobs=avg_lp
                )
                (seq_b.to(grad_seq.dtype) * grad_seq).sum().backward()

        if max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
        opt.step()

        agg_stats.merge(step_stats)
        losses.append(loss_scalar)
        margins.append(float(dpo_stats["reward_margin"]))
        accs.append(float(dpo_stats["accuracy"]))
        pairs_seen += cur_pps
        step += 1

        if log_every > 0 and (step == 1 or step % log_every == 0):
            elapsed_now = max(time.perf_counter() - t_start, 1e-6)
            print(
                f"[dpo:{mode}] step={step} pairs={pairs_seen} loss={losses[-1]:.4f} "
                f"margin={margins[-1]:.4f} acc={accs[-1]:.2f} pad_waste={agg_stats.pad_waste_pct:.1f}% "
                f"tok/s={agg_stats.active_tokens / elapsed_now:.0f}",
                flush=True,
            )

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    wall_sec = max(time.perf_counter() - t_start, 1e-6)
    peak_vram_gib = (
        round(float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 3), 4)
        if dev.type == "cuda"
        else 0.0
    )

    probe_c_end, probe_r_end = packed_dpo_pair_logprobs(
        model, probe_batches, n_pairs=len(probe_pairs), average_logprobs=avg_lp, frozen=True
    )
    last_chosen = float(probe_c_end.mean().item())
    last_rejected = float(probe_r_end.mean().item())
    displaced = likelihood_displacement(first_chosen, last_chosen, first_rejected, last_rejected)

    return {
        "mode": mode,
        "average_logprobs": avg_lp,
        "beta": beta,
        "status": "ran",
        "steps_completed": int(step),
        "pairs_seen": int(pairs_seen),
        "epochs_completed": round(float(pairs_seen) / max(float(n_pairs), 1.0), 4),
        "wall_time_sec": round(wall_sec, 4),
        "active_tokens_per_sec": round(float(agg_stats.active_tokens) / wall_sec, 2),
        "pairs_per_sec": round(float(pairs_seen) / wall_sec, 3),
        "peak_vram_gib": peak_vram_gib,
        "packing_stats": agg_stats.to_dict(),
        "first_loss": round(losses[0], 6) if losses else 0.0,
        "final_loss": round(losses[-1], 6) if losses else 0.0,
        "final_reward_margin": round(margins[-1], 6) if margins else 0.0,
        "mean_last5_reward_margin": round(sum(margins[-5:]) / max(len(margins[-5:]), 1), 6) if margins else 0.0,
        "final_pref_accuracy": round(accs[-1], 6) if accs else 0.0,
        "loss_curve": [round(x, 6) for x in losses],
        "margin_curve": [round(x, 6) for x in margins],
        "reference_unchanged": states_equal(ref_before, snapshot_state(reference)),
        "likelihood_displacement": displaced,
        "chosen_logprob_start": round(first_chosen, 6),
        "chosen_logprob_end": round(last_chosen, 6),
        "rejected_logprob_start": round(first_rejected, 6),
        "rejected_logprob_end": round(last_rejected, 6),
        "model": model,
        "tokenizer": tokenizer,
        "reference": reference,
    }
