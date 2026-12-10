"""Document-isolated sequence packing with ``cu_seqlens`` and per-document ``position_ids``.

Variable-length protocols (or interleaved multi-protocol trajectories) are packed into
fixed-capacity rows with Best-Fit Decreasing, and every row carries the metadata that
variable-length attention kernels need so two packed documents can never attend to each
other:

* ``cu_seqlens``  int32 cumulative document lengths ``[0, L1, L1+L2, ...]`` (FlashAttention
  ``flash_attn_varlen_func`` / ``cu_seqlens_q == cu_seqlens_k`` for self-attention);
* ``max_seqlen``  longest document in the row;
* ``position_ids`` restart at ``0`` for every document, so RoPE phases match the
  standalone forward pass (and HF FlashAttention-2 can re-derive ``cu_seqlens`` from them);
* ``doc_ids``      per-token document index (``-1`` for padding) for block-diagonal masks
  (SDPA / eager 4D additive mask, or a FlexAttention ``mask_mod``);
* ``labels``       ``-100`` on the first token of every document, so the last token of
  document ``i`` is never trained to predict the first token of document ``i + 1``.

``validate_pack`` checks all invariants; ``attention_leakage_probe`` measures, on a real
model, that perturbing one document changes neither the logits nor the gradients of any
other document in the same row.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Mapping, Sequence

IGNORE_INDEX = -100


@dataclass
class VarlenPack:
    input_ids: list[int]
    labels: list[int]
    position_ids: list[int]
    doc_ids: list[int]
    cu_seqlens: list[int]
    max_seqlen: int
    doc_keys: list[str]
    capacity: int
    n_pad: int = 0
    loss_mask: list[int] = field(default_factory=list)

    @property
    def n_docs(self) -> int:
        return len(self.cu_seqlens) - 1

    @property
    def used_tokens(self) -> int:
        return self.cu_seqlens[-1]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _bfd(lengths: Sequence[int], capacity: int) -> list[list[int]]:
    """Deterministic Best-Fit Decreasing over item indices."""
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    bins: list[list[int]] = []
    free: list[int] = []
    for i in order:
        L = lengths[i]
        best = -1
        for b, f in enumerate(free):
            if f >= L and (best < 0 or f < free[best]):
                best = b
                if f == L:
                    break
        if best < 0:
            bins.append([i])
            free.append(capacity - L)
        else:
            bins[best].append(i)
            free[best] -= L
    return bins


def _split_overflow(doc: Mapping[str, Any], capacity: int, overflow: str) -> list[dict[str, Any]]:
    ids = list(doc["input_ids"])
    mask = list(doc.get("loss_mask") or [1] * len(ids))
    key = str(doc.get("doc_key", ""))
    if len(ids) <= capacity:
        return [{"doc_key": key, "input_ids": ids, "loss_mask": mask}]
    if overflow == "error":
        raise ValueError(f"document {key!r} has {len(ids)} tokens > capacity {capacity}")
    if overflow == "truncate":
        return [{"doc_key": key, "input_ids": ids[:capacity], "loss_mask": mask[:capacity]}]
    if overflow == "split":
        return [{"doc_key": f"{key}@{k // capacity}", "input_ids": ids[k:k + capacity], "loss_mask": mask[k:k + capacity]}
                for k in range(0, len(ids), capacity)]
    raise ValueError(f"unknown overflow policy {overflow!r}")


def pack_documents(
    docs: Sequence[Mapping[str, Any]],
    *,
    max_seq_len: int,
    pad_token_id: int = 0,
    pad_to_max: bool = True,
    overflow: str = "split",
    min_doc_tokens: int = 2,
    window_size: int | None = None,
) -> list[VarlenPack]:
    """Pack ``docs`` (``{"doc_key", "input_ids", optional "loss_mask"}``) into isolated rows.

    ``overflow``: ``"split"`` (chunks become separate documents whose positions restart),
    ``"truncate"`` or ``"error"``. Documents shorter than ``min_doc_tokens`` are dropped.
    When ``window_size`` is set, Best-Fit-Decreasing runs within contiguous document windows
    of size ``window_size`` so pre-shuffled short and long task strata stay interleaved
    across packed rows instead of segregating all short documents into tail bins (#68).
    """
    if max_seq_len < 2:
        raise ValueError("max_seq_len must be >= 2")
    if window_size is not None and window_size < 1:
        raise ValueError("window_size must be >= 1 when provided")
    items: list[dict[str, Any]] = []
    for d in docs:
        for part in _split_overflow(d, max_seq_len, overflow):
            if len(part["input_ids"]) >= min_doc_tokens:
                if len(part["loss_mask"]) != len(part["input_ids"]):
                    raise ValueError(f"loss_mask length mismatch for {part['doc_key']!r}")
                items.append(part)
    packs: list[VarlenPack] = []
    step = len(items) if (window_size is None or len(items) == 0) else window_size
    for w0 in range(0, len(items), max(step, 1)):
        win = items[w0 : w0 + step]
        for b in _bfd([len(x["input_ids"]) for x in win], max_seq_len):
            b = sorted(b)  # stable order inside a row
            ids: list[int] = []
            labels: list[int] = []
            pos: list[int] = []
            doc_ids: list[int] = []
            lmask: list[int] = []
            cu = [0]
            keys = []
            for j, i in enumerate(b):
                x = win[i]
                L = len(x["input_ids"])
                ids.extend(int(t) for t in x["input_ids"])
                lab = [int(t) if m else IGNORE_INDEX for t, m in zip(x["input_ids"], x["loss_mask"])]
                lab[0] = IGNORE_INDEX
                labels.extend(lab)
                lmask.extend([0] + [int(bool(m)) for m in x["loss_mask"][1:]])
                pos.extend(range(L))
                doc_ids.extend([j] * L)
                cu.append(cu[-1] + L)
                keys.append(x["doc_key"])
            n_pad = max_seq_len - len(ids) if pad_to_max else 0
            ids.extend([pad_token_id] * n_pad)
            labels.extend([IGNORE_INDEX] * n_pad)
            pos.extend([0] * n_pad)
            doc_ids.extend([-1] * n_pad)
            lmask.extend([0] * n_pad)
            packs.append(VarlenPack(ids, labels, pos, doc_ids, cu, max(cu[k + 1] - cu[k] for k in range(len(cu) - 1)),
                                    keys, max_seq_len, n_pad, lmask))
    return packs


def validate_pack(pack: VarlenPack) -> None:
    """Raise ``AssertionError`` if any isolation invariant is broken."""
    cu = pack.cu_seqlens
    assert cu[0] == 0, "cu_seqlens must start at 0"
    assert all(b > a for a, b in zip(cu, cu[1:])), "cu_seqlens must be strictly increasing"
    assert cu[-1] + pack.n_pad == len(pack.input_ids), "cu_seqlens[-1] + n_pad must equal row length"
    assert len(pack.input_ids) <= pack.capacity, "row exceeds capacity"
    assert pack.max_seqlen == max(b - a for a, b in zip(cu, cu[1:])), "max_seqlen mismatch"
    for k, (a, b) in enumerate(zip(cu, cu[1:])):
        assert pack.position_ids[a:b] == list(range(b - a)), f"position_ids not reset in doc {k}"
        assert set(pack.doc_ids[a:b]) == {k}, f"doc_ids mismatch in doc {k}"
        assert pack.labels[a] == IGNORE_INDEX, f"first token of doc {k} must not be a target"
    assert all(d == -1 for d in pack.doc_ids[cu[-1]:]), "padding must have doc_id -1"
    assert all(lab == IGNORE_INDEX for lab in pack.labels[cu[-1]:]), "padding must not be supervised"


def packing_stats(packs: Sequence[VarlenPack]) -> dict[str, Any]:
    used = sum(p.used_tokens for p in packs)
    cap = sum(p.capacity for p in packs)
    return {"rows": len(packs), "documents": sum(p.n_docs for p in packs), "tokens": used,
            "capacity_tokens": cap, "packing_efficiency": round(used / cap, 4) if cap else None,
            "pad_fraction": round(1 - used / cap, 4) if cap else None,
            "mean_docs_per_row": round(sum(p.n_docs for p in packs) / len(packs), 3) if packs else None}


def flat_cu_seqlens(packs: Sequence[VarlenPack], *, include_padding: bool = True,
                    row_width: int | None = None) -> tuple[list[int], int]:
    """Batch-level ``cu_seqlens`` for a ``(1, sum(rows))`` flattened varlen call.

    With ``include_padding`` each row's padding tail becomes its own dummy segment, so the
    segments tile the whole flattened tensor (what varlen kernels expect). ``row_width``
    is the padded width of every row in that tensor (``collate_varlen`` pads all rows to
    the longest one); when given, each row's tail is ``row_width - used_tokens`` instead
    of ``n_pad``.
    """
    cu = [0]
    mx = 0
    for p in packs:
        base = cu[-1]
        for a, b in zip(p.cu_seqlens, p.cu_seqlens[1:]):
            cu.append(base + b)
            mx = max(mx, b - a)
        tail = p.n_pad if row_width is None else row_width - p.used_tokens
        if tail < 0:
            raise ValueError(f"row_width {row_width} < row tokens {p.used_tokens}")
        if include_padding and tail:
            cu.append(cu[-1] + tail)
            mx = max(mx, tail)
    return cu, mx


# ---------------------------------------------------------------------------
# torch helpers (imported lazily so the packer itself stays dependency-free)
# ---------------------------------------------------------------------------


def collate_varlen(packs: Sequence[VarlenPack], *, device: Any = None) -> dict[str, Any]:
    import torch

    if not packs:
        raise ValueError("no packs to collate")
    width = max(len(p.input_ids) for p in packs)
    def pad(xs: list[int], v: int) -> list[int]:
        return xs + [v] * (width - len(xs))
    t = lambda rows, dt=torch.long: torch.tensor(rows, dtype=dt, device=device)  # noqa: E731
    cu, mx = flat_cu_seqlens(packs, row_width=width)
    return {
        "input_ids": t([pad(p.input_ids, 0) for p in packs]),
        "labels": t([pad(p.labels, IGNORE_INDEX) for p in packs]),
        "position_ids": t([pad(p.position_ids, 0) for p in packs]),
        "doc_ids": t([pad(p.doc_ids, -1) for p in packs]),
        "cu_seqlens": [torch.tensor(p.cu_seqlens, dtype=torch.int32, device=device) for p in packs],
        "cu_seqlens_flat": torch.tensor(cu, dtype=torch.int32, device=device),
        "max_seqlen": mx,
    }


def block_causal_mask_from_doc_ids(doc_ids: Any, dtype: Any = None) -> Any:
    """Additive 4D mask ``(B, 1, S, S)``: attend iff same document and ``k <= q``.

    Padding queries attend only to themselves so softmax never sees an all ``-inf`` row.
    """
    import torch

    dtype = dtype or torch.float32
    _, S = doc_ids.shape
    causal = torch.ones((S, S), dtype=torch.bool, device=doc_ids.device).tril()
    same = (doc_ids[:, :, None] == doc_ids[:, None, :]) & (doc_ids[:, :, None] >= 0)
    allow = (same & causal) | ((doc_ids < 0)[:, :, None] & torch.eye(S, dtype=torch.bool, device=doc_ids.device))
    mask = torch.zeros(allow.shape, dtype=dtype, device=doc_ids.device)
    return mask.masked_fill(~allow, torch.finfo(dtype).min)[:, None]


def doc_ids_from_cu_seqlens(cu_seqlens: Sequence[int], total: int) -> list[int]:
    out = [-1] * total
    for k, (a, b) in enumerate(zip(cu_seqlens, cu_seqlens[1:])):
        out[a:b] = [k] * (b - a)
    return out


def flex_document_mask_mod(doc_ids: Any) -> Callable[[Any, Any, Any, Any], Any]:
    """``mask_mod`` for ``torch.nn.attention.flex_attention.create_block_mask``."""

    def mask_mod(b, h, q_idx, kv_idx):  # noqa: ANN001
        return (doc_ids[b, q_idx] == doc_ids[b, kv_idx]) & (doc_ids[b, q_idx] >= 0) & (kv_idx <= q_idx)

    return mask_mod


def attention_leakage_probe(model: Any, batch: Mapping[str, Any], *, row: int = 0, perturb_doc: int = 0,
                            vocab_size: int | None = None, seed: int = 0) -> dict[str, float]:
    """Perturb all tokens of one document and measure the effect on the other documents.

    Returns ``max_logit_delta_other_docs`` (forward leakage) and
    ``max_grad_other_docs_wrt_perturbed_embeddings`` (backward leakage). Both are exactly
    ``0.0`` when isolation holds.
    """
    import torch

    ids = batch["input_ids"].clone()
    doc = batch["doc_ids"]
    mask = block_causal_mask_from_doc_ids(doc, dtype=next(model.parameters()).dtype)
    pos = batch["position_ids"]
    target = doc[row] == perturb_doc
    others = (doc[row] >= 0) & ~target
    vocab = vocab_size or int(model.get_input_embeddings().weight.shape[0])
    g = torch.Generator().manual_seed(seed)
    ids2 = ids.clone()
    ids2[row, target] = torch.randint(0, vocab, (int(target.sum()),), generator=g).to(ids.device)
    with torch.no_grad():
        a = model(input_ids=ids, attention_mask=mask, position_ids=pos).logits
        b = model(input_ids=ids2, attention_mask=mask, position_ids=pos).logits
    fwd = float((a[row, others] - b[row, others]).abs().max()) if bool(others.any()) else 0.0
    emb = model.get_input_embeddings()(ids).detach().requires_grad_(True)
    out = model(inputs_embeds=emb, attention_mask=mask, position_ids=pos).logits
    out[row, others].float().pow(2).sum().backward()
    bwd = float(emb.grad[row, target].abs().max())
    return {"max_logit_delta_other_docs": fwd, "max_grad_other_docs_wrt_perturbed_embeddings": bwd}


def per_document_nll(logits: Any, labels: Any, doc_ids: Any) -> Any:
    """Equal-per-document sequence-normalized NLL over packed rows (#68).

    Computes ``(1 / D) * sum_d (1 / |C_d|) * sum_{t in C_d} CE(logits_{t-1}, labels_t)``
    so short structured targets (e.g. 50-token JSON action lists) receive the same
    per-example gradient weight as 700-token multi-protocol trajectories.
    """
    import torch
    import torch.nn.functional as F

    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    shift_docs = doc_ids[:, 1:].contiguous()
    B, S1, V = shift_logits.shape
    tok_nll = F.cross_entropy(
        shift_logits.view(-1, V),
        shift_labels.view(-1),
        ignore_index=IGNORE_INDEX,
        reduction="none",
    ).view(B, S1)

    doc_losses = []
    for b in range(B):
        valid_b = shift_labels[b] != IGNORE_INDEX
        if not bool(valid_b.any()):
            continue
        for d in torch.unique(shift_docs[b, valid_b]).tolist():
            if d < 0:
                continue
            m_bd = valid_b & (shift_docs[b] == d)
            if bool(m_bd.any()):
                doc_losses.append(tok_nll[b, m_bd].mean())
    if not doc_losses:
        return shift_logits.sum() * 0.0
    return torch.stack(doc_losses).mean()


__all__ = [
    "IGNORE_INDEX", "VarlenPack", "attention_leakage_probe", "block_causal_mask_from_doc_ids", "collate_varlen",
    "doc_ids_from_cu_seqlens", "flat_cu_seqlens", "flex_document_mask_mod", "pack_documents", "packing_stats",
    "per_document_nll", "validate_pack",
]
