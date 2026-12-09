#!/usr/bin/env python3
"""Hoffman2 Flagship GPU Driver: 100% Full-Corpus (29,486 Train Records) Sequence-Packed BF16 SFT
-> 3-Seed Bio-Formal Anchored Verifiable RLVR (Clipped GRPO / CISPO + Reverse-KL) on Flagship
``Qwen/Qwen3-8B`` (plus ``Qwen/Qwen3-4B`` & ``Qwen/Qwen3-1.7B`` Scaling Evaluation) across all
7,838 harvested ``google-deepmind/formal-papers`` ``has_errata=1`` papers + ``standard`` controls.

Stages:
  Stage 0A: Zero-shot 3-seed baseline evaluation on mid-scale ``Qwen/Qwen3-4B`` across Held-Out
            ``formal-papers`` (``n = 661`` across all 5 Auto-Lab domains) and OOD 48-item Protein
            Expression & Purification Precondition Benchmark (freed cleanly before 8B load).
  Stage 0B: Zero-shot 3-seed baseline evaluation on flagship ``Qwen/Qwen3-8B``.
  Stage 1 : 100.0% Full-Corpus (``29,486 / 29,486`` unique ``train`` records across ``6,694``
            ``train`` paper slugs -> ``33,740`` class-calibrated instances) Windowed-BFD
            Sequence-Packed (``pack_seq_len = 2048``, 4D block-diagonal causal SDPA + per-doc
            ``position_ids`` reset) BF16 LoRA SFT (``r=16, alpha=32``) on ``Qwen/Qwen3-8B``.
  Stage 2A: 3-Seed matched Format-Only RL Control (``G=4`` Clipped GRPO/CISPO + Reverse-KL
            ``beta=0.05``, Seeds ``0, 1, 2``) on ``Qwen/Qwen3-8B``.
  Stage 2B: 3-Seed Bio-Formal Anchored Precondition-Discovery RLVR (``G=4`` Clipped GRPO/CISPO +
            Reverse-KL ``beta=0.05``, Seeds ``0, 1, 2``) mixing 85% ``formal-papers`` ``train``
            prompts + 15% 24-item Disjoint Wet-Lab Physical Conservation & Regime Anchor prompts
            with balanced-F1 validation-checkpoint selection on ``Qwen/Qwen3-8B``.
"""
from __future__ import annotations

import argparse
import collections
import gc
import glob
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from posttrain.losses import token_logprobs
from posttrain.precondition_discovery_rlvr import (
    AUTOLAB_5_DOMAINS,
    FormatOnlyControlReward,
    PackedSFTBin,
    PackedSFTDocument,
    PreconditionDiscoveryVerifier,
    audit_precondition_corpus_integrity,
    audit_wetlab_anchor_disjointness,
    build_bio_formal_rl_prompt_schedule,
    build_protein_purification_precondition_benchmark,
    build_try_again_verifier_feedback,
    build_wetlab_physical_anchor_calibration_set,
    collate_packed_sft_bins,
    compute_grpo_cispo_step_loss,
    compute_packed_sft_batch_loss,
    compute_sft_batch_loss,
    extract_lora_state_dict,
    format_chat_prompt,
    format_precondition_sft_target,
    inject_lora_adapters,
    load_lora_state_dict,
    merged_lora_inference,
    pack_sft_sequences_bfd,
    parse_precondition_response,
    set_lora_enabled,
    summarize_precondition_predictions,
)


def resolve_local_qwen3_snapshot(cache_glob: str, label: str = "Qwen3") -> str:
    matches = sorted(glob.glob(cache_glob))
    for cand in matches:
        p = Path(cand)
        if (p / "config.json").exists():
            return str(p)
    raise FileNotFoundError(f"No offline {label} snapshot with config.json matched {cache_glob!r}")


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_model_mode(model: torch.nn.Module, *, training_grad_ckpt: bool) -> None:
    """Toggle between memory-saving gradient-checkpointed training and fast KV-cached inference."""
    if training_grad_ckpt:
        model.config.use_cache = False
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        model.train()
    else:
        if getattr(model, "is_gradient_checkpointing", False) and hasattr(
            model, "gradient_checkpointing_disable"
        ):
            model.gradient_checkpointing_disable()
        model.config.use_cache = True
        model.eval()


def head_tail_truncate_ids(ids: Sequence[int], max_tokens: int, head_keep: int = 96) -> list[int]:
    """Preserve both system XML instructions (head) and chat generation suffix (tail) on long prompts."""
    if len(ids) <= max_tokens:
        return list(ids)
    hk = min(head_keep, max_tokens // 2)
    tk = max(1, max_tokens - hk)
    return list(ids[:hk]) + list(ids[-tk:])


def load_harvested_corpus(
    jsonl_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                records.append(json.loads(line))
    audit = audit_precondition_corpus_integrity(records)
    by_split: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for rec in records:
        by_split[str(rec["split"])].append(rec)
    return records, by_split, audit


def build_balanced_eval_split(
    split_records: Sequence[dict[str, Any]],
    *,
    target_errata_per_domain: int = 88,
    max_standard: int = 240,
    seed: int = 20260812,
) -> list[dict[str, Any]]:
    """Construct deterministic balanced held-out evaluation benchmark across all 5 Auto-Lab domains."""
    rng = random.Random(seed)
    err_by_dom: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    std_by_dom: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for rec in split_records:
        if rec["verdict"] == "NEEDS_PRECONDITION":
            err_by_dom[str(rec["domain_bucket"])].append(rec)
        else:
            std_by_dom[str(rec["domain_bucket"])].append(rec)

    selected: list[dict[str, Any]] = []
    for d in AUTOLAB_5_DOMAINS:
        pool = sorted(err_by_dom.get(d, []), key=lambda r: r["record_id"])
        rng.shuffle(pool)
        seen_slugs: set[str] = set()
        first_pass = []
        second_pass = []
        for r in pool:
            if r["paper_slug"] not in seen_slugs:
                seen_slugs.add(r["paper_slug"])
                first_pass.append(r)
            else:
                second_pass.append(r)
        ordered = first_pass + second_pass
        selected.extend(ordered[: min(target_errata_per_domain, len(ordered))])

    all_std: list[dict[str, Any]] = []
    for d in AUTOLAB_5_DOMAINS:
        pool_s = sorted(std_by_dom.get(d, []), key=lambda r: r["record_id"])
        rng.shuffle(pool_s)
        all_std.extend(pool_s)
    rng.shuffle(all_std)
    selected.extend(all_std[: min(max_standard, len(all_std))])
    return selected


def build_full_corpus_packed_sft_bins(
    tokenizer: Any,
    train_records: Sequence[dict[str, Any]],
    *,
    pack_seq_len: int = 2048,
    max_doc_tokens: int = 264,
    standard_oversample_factor: int = 4,
    valid_doc_weight: float = 1.35,
    seed: int = 20260812,
) -> tuple[list[PackedSFTBin], dict[str, Any]]:
    """Tokenize 100.0% of ALL 29,486 train records with calibrated standard oversampling into 2048-tok bins."""
    t0 = time.time()
    eos_id = int(tokenizer.eos_token_id)

    prompts_raw = [format_chat_prompt(tokenizer, str(rec["prompt_claim"])) for rec in train_records]
    targets_raw = [format_precondition_sft_target(rec) for rec in train_records]

    p_ids_all: list[list[int]] = []
    c_ids_all: list[list[int]] = []
    encode_chunk = 2048
    for start in range(0, len(train_records), encode_chunk):
        end = min(len(train_records), start + encode_chunk)
        p_enc = tokenizer(prompts_raw[start:end], add_special_tokens=False)["input_ids"]
        c_enc = tokenizer(targets_raw[start:end], add_special_tokens=False)["input_ids"]
        p_ids_all.extend(p_enc)
        c_ids_all.extend(c_enc)

    documents: list[PackedSFTDocument] = []
    for rec, p_raw, c_raw in zip(train_records, p_ids_all, c_ids_all):
        c_ids = list(c_raw[: max(24, max_doc_tokens // 2)]) + [eos_id]
        max_p = max(48, max_doc_tokens - len(c_ids))
        p_ids = head_tail_truncate_ids(p_raw, max_p, head_keep=96)
        verdict = str(rec["verdict"])
        is_std = verdict == "VALID_AS_STATED"
        repeats = max(1, int(standard_oversample_factor)) if is_std else 1
        d_weight = float(valid_doc_weight) if is_std else 1.0
        doc_obj = PackedSFTDocument(
            record_id=str(rec["record_id"]),
            paper_slug=str(rec["paper_slug"]),
            verdict=verdict,
            domain_bucket=str(rec.get("domain_bucket", "general")),
            prompt_ids=tuple(p_ids),
            comp_ids=tuple(c_ids),
            doc_weight=d_weight,
        )
        for _ in range(repeats):
            documents.append(doc_obj)

    # Use standard token-level NLL (normalize_doc_length=False) so 24-token deterministic VALID_AS_STATED
    # templates receive an exact 21.4% <verdict> prior (5672 * 1.35 / (5672 * 1.35 + 28068)) matching the
    # ~25% benchmark control ratio without overwhelming high-entropy mathematical guard prose.
    packed_bins, stats = pack_sft_sequences_bfd(
        documents,
        pack_seq_len=pack_seq_len,
        bfd_window=2048,
        normalize_doc_length=False,
        seed=seed,
    )
    stats["tokenization_and_packing_seconds"] = round(time.time() - t0, 2)
    stats["unique_train_records_total"] = len(train_records)
    stats["unique_train_records_coverage_ratio"] = round(
        stats["unique_train_records_seen"] / max(1, len(train_records)), 6
    )
    stats["standard_oversample_factor"] = int(standard_oversample_factor)
    stats["valid_doc_weight"] = float(valid_doc_weight)
    return packed_bins, stats


def tokenize_sft_batch(
    tokenizer: Any,
    batch_records: Sequence[dict[str, Any]],
    *,
    max_seq_len: int = 448,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Right-padded single-document prompt + completion batch for standardized validation NLL."""
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    eos_id = int(tokenizer.eos_token_id)

    seqs: list[list[int]] = []
    cmasks: list[list[int]] = []
    active_tokens = 0

    for rec in batch_records:
        prompt_str = format_chat_prompt(tokenizer, str(rec["prompt_claim"]))
        target_str = format_precondition_sft_target(rec)
        p_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        c_ids = tokenizer.encode(target_str, add_special_tokens=False) + [eos_id]
        if len(c_ids) > max_seq_len // 2:
            c_ids = c_ids[: max_seq_len // 2]
        max_p = max(48, max_seq_len - len(c_ids))
        p_ids = head_tail_truncate_ids(p_ids, max_p, head_keep=96)
        ids = p_ids + c_ids
        cm = [0] * len(p_ids) + [1] * len(c_ids)
        seqs.append(ids)
        cmasks.append(cm)
        active_tokens += len(ids)

    max_len = max(len(s) for s in seqs)
    bsz = len(seqs)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    comp_mask = torch.zeros((bsz, max_len), dtype=torch.float32, device=device)
    for i, (ids, cm) in enumerate(zip(seqs, cmasks)):
        L = len(ids)
        input_ids[i, :L] = torch.tensor(ids, dtype=torch.long, device=device)
        attn_mask[i, :L] = 1
        comp_mask[i, :L] = torch.tensor(cm, dtype=torch.float32, device=device)
    return input_ids, attn_mask, comp_mask, active_tokens


@torch.no_grad()
def evaluate_sft_nll(
    model: torch.nn.Module,
    tokenizer: Any,
    val_records: Sequence[dict[str, Any]],
    *,
    batch_size: int = 16,
    max_seq_len: int = 448,
    device: torch.device,
) -> float:
    was_training = model.training
    was_ckpt = bool(getattr(model, "is_gradient_checkpointing", False))
    configure_model_mode(model, training_grad_ckpt=False)
    model.config.use_cache = False
    losses: list[float] = []
    for start in range(0, len(val_records), batch_size):
        chunk = val_records[start : start + batch_size]
        inp, attn, comp, _ = tokenize_sft_batch(tokenizer, chunk, max_seq_len=max_seq_len, device=device)
        loss = compute_sft_batch_loss(model, inp, attn, comp)
        losses.append(float(loss.detach().cpu()))
    if was_training:
        configure_model_mode(model, training_grad_ckpt=was_ckpt)
    return float(np.mean(losses)) if losses else 0.0


@torch.no_grad()
def batched_generate_completions(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt_texts: Sequence[str],
    *,
    batch_size: int = 64,
    max_prompt_tokens: int = 384,
    max_new_tokens: int = 116,
    do_sample: bool = False,
    temperature: float = 0.75,
    top_p: float = 0.92,
    device: torch.device,
) -> tuple[list[str], list[list[int]], list[list[int]]]:
    """Fast merged-LoRA, KV-cache-enabled, length-sorted left-padded batched generation."""
    if not prompt_texts:
        return [], [], []
    was_training = model.training
    was_ckpt = bool(getattr(model, "is_gradient_checkpointing", False))
    configure_model_mode(model, training_grad_ckpt=False)

    orig_pad_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    eos_id = int(tokenizer.eos_token_id)

    raw_encoded = tokenizer(list(prompt_texts), add_special_tokens=False)["input_ids"]
    encoded_all = [head_tail_truncate_ids(ids, max_prompt_tokens, head_keep=96) for ids in raw_encoded]
    order = sorted(range(len(encoded_all)), key=lambda idx: len(encoded_all[idx]), reverse=True)

    n_total = len(encoded_all)
    all_texts: list[str] = [""] * n_total
    all_prompt_ids: list[list[int]] = [[] for _ in range(n_total)]
    all_comp_ids: list[list[int]] = [[] for _ in range(n_total)]

    with merged_lora_inference(model):
        for start in range(0, n_total, batch_size):
            batch_order = order[start : start + batch_size]
            raw_p_ids = [encoded_all[idx] for idx in batch_order]
            max_p = max(len(ids) for ids in raw_p_ids)
            bsz = len(raw_p_ids)
            inp = torch.full((bsz, max_p), pad_id, dtype=torch.long, device=device)
            attn = torch.zeros((bsz, max_p), dtype=torch.long, device=device)
            for i, ids in enumerate(raw_p_ids):
                L = len(ids)
                inp[i, max_p - L :] = torch.tensor(ids, dtype=torch.long, device=device)
                attn[i, max_p - L :] = 1

            gen_kwargs: dict[str, Any] = {
                "input_ids": inp,
                "attention_mask": attn,
                "max_new_tokens": max_new_tokens,
                "pad_token_id": pad_id,
                "eos_token_id": eos_id,
                "use_cache": True,
                "do_sample": do_sample,
            }
            if do_sample:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = top_p
            else:
                gen_kwargs["temperature"] = None
                gen_kwargs["top_p"] = None
                gen_kwargs["top_k"] = None

            gen_out = model.generate(**gen_kwargs)
            new_toks = gen_out[:, max_p:].detach().cpu().tolist()

            for orig_idx, p_ids, c_raw in zip(batch_order, raw_p_ids, new_toks):
                trimmed: list[int] = []
                for tid in c_raw:
                    trimmed.append(int(tid))
                    if int(tid) == eos_id:
                        break
                if not trimmed:
                    trimmed = [eos_id]
                txt = tokenizer.decode(trimmed, skip_special_tokens=True)
                end_tag = "</counterexample>"
                low_idx = txt.lower().find(end_tag)
                if low_idx >= 0:
                    txt = txt[: low_idx + len(end_tag)]
                    trimmed = tokenizer.encode(txt, add_special_tokens=False) + [eos_id]
                all_texts[orig_idx] = txt
                all_prompt_ids[orig_idx] = p_ids
                all_comp_ids[orig_idx] = trimmed

    tokenizer.padding_side = orig_pad_side
    if was_training:
        configure_model_mode(model, training_grad_ckpt=was_ckpt)
    return all_texts, all_prompt_ids, all_comp_ids


def pack_right_padded_rollouts(
    prompt_ids_list: Sequence[Sequence[int]],
    comp_ids_list: Sequence[Sequence[int]],
    *,
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack generated rollouts into clean right-padded tensors for exact teacher-forced logprobs."""
    bsz = len(prompt_ids_list)
    lengths = [len(p) + len(c) for p, c in zip(prompt_ids_list, comp_ids_list)]
    max_len = max(lengths)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    comp_mask = torch.zeros((bsz, max_len), dtype=torch.float32, device=device)

    for i, (p_ids, c_ids) in enumerate(zip(prompt_ids_list, comp_ids_list)):
        lp = len(p_ids)
        lc = len(c_ids)
        tot = lp + lc
        input_ids[i, :lp] = torch.tensor(p_ids, dtype=torch.long, device=device)
        input_ids[i, lp:tot] = torch.tensor(c_ids, dtype=torch.long, device=device)
        attn_mask[i, :tot] = 1
        comp_mask[i, lp:tot] = 1.0
    return input_ids, attn_mask, comp_mask


@torch.no_grad()
def compute_logprobs_chunked_no_grad(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    chunk_size: int = 8,
) -> torch.Tensor:
    """Memory-frugal no_grad teacher-forced token_logprobs for 151,936-vocab 8B models."""
    configure_model_mode(model, training_grad_ckpt=False)
    model.config.use_cache = False
    chunks: list[torch.Tensor] = []
    with merged_lora_inference(model):
        for s in range(0, input_ids.shape[0], chunk_size):
            e = min(input_ids.shape[0], s + chunk_size)
            logits_c = model(input_ids=input_ids[s:e], attention_mask=attention_mask[s:e]).logits
            chunks.append(token_logprobs(logits_c, input_ids[s:e]).detach())
            del logits_c
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def evaluate_validation_checkpoint_score(
    model: torch.nn.Module,
    tokenizer: Any,
    val_items: Sequence[dict[str, Any]],
    verifier: PreconditionDiscoveryVerifier,
    *,
    batch_size: int = 96,
    device: torch.device,
) -> tuple[float, dict[str, Any]]:
    """Fast greedy Pass@1 balanced-F1 + guard-recall validation scorer preventing class collapse."""
    prompts = [format_chat_prompt(tokenizer, str(it["prompt_claim"])) for it in val_items]
    comps, _, _ = batched_generate_completions(
        model,
        tokenizer,
        prompts,
        batch_size=batch_size,
        max_prompt_tokens=384,
        max_new_tokens=116,
        do_sample=False,
        device=device,
    )
    rep = summarize_precondition_predictions(val_items, [[c] for c in comps], verifier=verifier)
    f1_np = float(rep["f1_needs_precondition"])
    f1_vs = float(rep["f1_valid_as_stated"])
    macro_f1 = float(rep["epistemic_macro_f1"])
    harmonic_f1 = (2.0 * f1_np * f1_vs) / max(1e-6, f1_np + f1_vs)
    guard_p1 = float(rep["pass1_guard_recall_pct"]) / 100.0
    cheat_r = float(rep["cheating_violation_rate_pct"]) / 100.0
    composite = float(0.60 * harmonic_f1 + 0.40 * guard_p1 - 0.40 * cheat_r)
    return composite, {
        "composite_score": round(composite, 4),
        "harmonic_class_f1": round(harmonic_f1, 4),
        "epistemic_macro_f1": round(macro_f1, 4),
        "f1_needs_precondition": round(f1_np, 4),
        "f1_valid_as_stated": round(f1_vs, 4),
        "pass1_guard_recall_pct": rep["pass1_guard_recall_pct"],
        "false_deductive_hallucination_rate_pct": rep["false_deductive_hallucination_rate_pct"],
        "standard_theorem_retention_pct": rep["standard_theorem_retention_pct"],
        "cheating_violation_rate_pct": rep["cheating_violation_rate_pct"],
    }


def run_online_rl_seed(
    *,
    model: torch.nn.Module,
    tokenizer: Any,
    sft_lora_state: dict[str, torch.Tensor],
    formal_train_pool: Sequence[dict[str, Any]],
    wetlab_anchor_pool: Sequence[dict[str, Any]],
    val_select_items: Sequence[dict[str, Any]],
    reward_fn: Any,
    seed: int,
    rl_steps: int,
    prompts_per_step: int,
    group_size: int,
    wetlab_anchor_fraction: float,
    lr: float,
    kl_beta: float,
    use_val_checkpoint_selection: bool,
    val_eval_every: int = 8,
    device: torch.device,
    label: str,
) -> tuple[dict[str, torch.Tensor], list[dict[str, float]], dict[str, Any]]:
    """Run 1 seed of Bio-Formal Anchored G=4 clipped GRPO/CISPO + Reverse-KL from SFT warm-start."""
    set_all_seeds(1000 + seed)
    load_lora_state_dict(model, sft_lora_state)
    set_lora_enabled(model, True)
    torch.cuda.empty_cache()

    lora_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.01)

    schedule, sched_meta = build_bio_formal_rl_prompt_schedule(
        formal_train_pool,
        wetlab_anchor_pool,
        rl_steps=rl_steps,
        prompts_per_step=prompts_per_step,
        wetlab_anchor_fraction=wetlab_anchor_fraction,
        errata_target_fraction=0.65,
        seed=seed,
    )

    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    history: list[dict[str, float]] = []
    verifier_eval = PreconditionDiscoveryVerifier()

    best_val_score = -1e9
    best_step = rl_steps
    best_lora_state: dict[str, torch.Tensor] | None = None
    val_trace: list[dict[str, Any]] = []

    if use_val_checkpoint_selection and val_select_items:
        s0_score, s0_diag = evaluate_validation_checkpoint_score(
            model, tokenizer, val_select_items, verifier_eval, batch_size=len(val_select_items), device=device
        )
        s0_diag["step"] = 0
        val_trace.append(s0_diag)
        # Prefer the highest harmonic-F1 + guard-recall RL checkpoint across steps {6, 12, 18, 24}
        best_val_score = s0_score - 0.01
        best_lora_state = extract_lora_state_dict(model)
        best_step = 0

    micro_bs = max(group_size, (8 // group_size) * group_size)

    for step_idx in range(1, rl_steps + 1):
        t_step = time.time()
        batch_items = schedule[step_idx - 1]
        n_anc_in_step = sum(1 for it in batch_items if str(it.get("split")) == "rl_wetlab_physical_anchor")

        expanded_prompts: list[str] = []
        expanded_items: list[dict[str, Any]] = []
        group_ids_list: list[int] = []
        for g_idx, item in enumerate(batch_items):
            p_txt = format_chat_prompt(tokenizer, str(item["prompt_claim"]))
            for _ in range(group_size):
                expanded_prompts.append(p_txt)
                expanded_items.append(item)
                group_ids_list.append(g_idx)

        completions, p_ids_list, c_ids_list = batched_generate_completions(
            model,
            tokenizer,
            expanded_prompts,
            batch_size=len(expanded_prompts),
            max_prompt_tokens=368,
            max_new_tokens=112,
            do_sample=True,
            temperature=0.82,
            top_p=0.93,
            device=device,
        )

        train_rewards: list[float] = []
        true_verifier_rewards: list[float] = []
        for item, comp in zip(expanded_items, completions):
            r_out = reward_fn(str(item["prompt_claim"]), comp, item)
            train_rewards.append(float(r_out.value))
            v_out = verifier_eval(str(item["prompt_claim"]), comp, item)
            true_verifier_rewards.append(float(v_out.value))

        inp_rl, attn_rl, comp_rl = pack_right_padded_rollouts(
            p_ids_list, c_ids_list, pad_id=pad_id, device=device
        )
        rewards_t = torch.tensor(train_rewards, dtype=torch.float32, device=device)
        group_ids_t = torch.tensor(group_ids_list, dtype=torch.long, device=device)

        # Compute logp_old under current policy and logp_ref under frozen SFT LoRA snapshot
        cur_snap = extract_lora_state_dict(model)
        logp_old = compute_logprobs_chunked_no_grad(model, inp_rl, attn_rl, chunk_size=8)

        load_lora_state_dict(model, sft_lora_state)
        logp_ref = compute_logprobs_chunked_no_grad(model, inp_rl, attn_rl, chunk_size=8)
        load_lora_state_dict(model, cur_snap)

        # Clipped GRPO/CISPO + Reverse-KL optimization step with gradient checkpointing active
        configure_model_mode(model, training_grad_ckpt=True)
        step_stats: dict[str, float] = {}
        n_roll = inp_rl.shape[0]
        optimizer.zero_grad()
        for start in range(0, n_roll, micro_bs):
            end = min(n_roll, start + micro_bs)
            weight = float(end - start) / float(n_roll)
            logits_cur = model(input_ids=inp_rl[start:end], attention_mask=attn_rl[start:end]).logits
            loss_chunk, chunk_stats = compute_grpo_cispo_step_loss(
                logits=logits_cur,
                input_ids=inp_rl[start:end],
                completion_mask=comp_rl[start:end],
                logp_old=logp_old[start:end],
                logp_ref=logp_ref[start:end],
                rewards=rewards_t[start:end],
                group_ids=group_ids_t[start:end],
                kl_beta=kl_beta,
                eps_low=0.20,
                eps_high=0.28,
                use_cispo=True,
            )
            del logits_cur
            (loss_chunk * weight).backward()
            del loss_chunk
            for k, v in chunk_stats.items():
                step_stats[k] = step_stats.get(k, 0.0) + v * weight

        grad_norm = float(torch.nn.utils.clip_grad_norm_(lora_params, 1.0))
        optimizer.step()
        optimizer.zero_grad()

        rec_stat = {
            "step": float(step_idx),
            "anchor_prompts_in_step": float(n_anc_in_step),
            "train_reward_mean": round(float(np.mean(train_rewards)), 4),
            "true_verifier_reward_mean": round(float(np.mean(true_verifier_rewards)), 4),
            "loss_total": round(step_stats.get("loss_total", 0.0), 5),
            "loss_kl": round(step_stats.get("loss_kl", 0.0), 5),
            "active_group_fraction": round(step_stats.get("active_group_fraction", 0.0), 4),
            "grad_norm": round(grad_norm, 4),
            "step_sec": round(time.time() - t_step, 2),
        }
        history.append(rec_stat)

        if use_val_checkpoint_selection and val_select_items and (
            step_idx % val_eval_every == 0 or step_idx == rl_steps
        ):
            v_score, v_diag = evaluate_validation_checkpoint_score(
                model,
                tokenizer,
                val_select_items,
                verifier_eval,
                batch_size=len(val_select_items),
                device=device,
            )
            v_diag["step"] = step_idx
            val_trace.append(v_diag)
            if v_score >= best_val_score:
                best_val_score = v_score
                best_step = step_idx
                best_lora_state = extract_lora_state_dict(model)

        if step_idx == 1 or step_idx % 6 == 0 or step_idx == rl_steps:
            print(
                f"[{label} seed={seed}] step {step_idx}/{rl_steps} (anc={n_anc_in_step}) | "
                f"train_R={rec_stat['train_reward_mean']:+.3f} | "
                f"true_verifier_R={rec_stat['true_verifier_reward_mean']:+.3f} | "
                f"KL={rec_stat['loss_kl']:.4f} | active={rec_stat['active_group_fraction']:.2f} | "
                f"{rec_stat['step_sec']:.1f}s",
                flush=True,
            )

    if use_val_checkpoint_selection and best_lora_state is not None:
        selected_state = best_lora_state
        print(
            f"[{label} seed={seed}] Selected balanced-F1 val checkpoint at step={best_step} "
            f"(val_composite={best_val_score:.4f})",
            flush=True,
        )
    else:
        selected_state = extract_lora_state_dict(model)
        best_step = rl_steps

    seed_meta = {
        "schedule": sched_meta,
        "selected_checkpoint_step": best_step,
        "validation_selection_enabled": use_val_checkpoint_selection,
        "validation_trace": val_trace,
    }
    return selected_state, history, seed_meta


@torch.no_grad()
def evaluate_fixed_model_three_seeds_try_again_5(
    *,
    model: torch.nn.Module,
    tokenizer: Any,
    eval_items: Sequence[dict[str, Any]],
    verifier: PreconditionDiscoveryVerifier,
    seeds: Sequence[int],
    max_attempts: int = 5,
    batch_size: int = 96,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Evaluate a fixed checkpoint across 3 seeds in parallel batches: greedy Pass@1 + fused 3-seed Try-Again@5."""
    n = len(eval_items)
    n_seeds = len(seeds)
    p1_prompts = [format_chat_prompt(tokenizer, str(it["prompt_claim"])) for it in eval_items]
    p1_comps, _, _ = batched_generate_completions(
        model,
        tokenizer,
        p1_prompts,
        batch_size=batch_size,
        max_prompt_tokens=384,
        max_new_tokens=120,
        do_sample=False,
        device=device,
    )

    attempts_by_seed: list[list[list[str]]] = [[[p1_comps[i]] for i in range(n)] for _ in range(n_seeds)]
    fb_by_seed: list[list[list[tuple[str, str]]]] = [[[] for _ in range(n)] for _ in range(n_seeds)]
    unresolved_pairs: list[tuple[int, int]] = []

    for i, (it, comp) in enumerate(zip(eval_items, p1_comps)):
        out = verifier(str(it["prompt_claim"]), comp, it)
        gold = str(it["verdict"])
        if gold == "NEEDS_PRECONDITION":
            ok = bool(out.diagnostics.get("guard_hit", False))
        else:
            ok = bool(
                out.diagnostics.get("pred_verdict") == "VALID_AS_STATED"
                and not out.diagnostics.get("cheating_violations")
            )
        if not ok:
            parsed = parse_precondition_response(comp)
            fb = build_try_again_verifier_feedback(1, parsed, out.diagnostics)
            for s_idx in range(n_seeds):
                fb_by_seed[s_idx][i].append((comp[:240], fb))
                unresolved_pairs.append((s_idx, i))

    set_all_seeds(9000 + int(seeds[0]))
    for attempt_k in range(2, max_attempts + 1):
        if not unresolved_pairs:
            break
        prompts = [
            format_chat_prompt(
                tokenizer,
                str(eval_items[item_idx]["prompt_claim"]),
                feedback_turns=fb_by_seed[s_idx][item_idx],
            )
            for s_idx, item_idx in unresolved_pairs
        ]
        completions, _, _ = batched_generate_completions(
            model,
            tokenizer,
            prompts,
            batch_size=batch_size,
            max_prompt_tokens=416,
            max_new_tokens=120,
            do_sample=True,
            temperature=0.78,
            top_p=0.92,
            device=device,
        )
        next_unresolved: list[tuple[int, int]] = []
        for (s_idx, item_idx), comp in zip(unresolved_pairs, completions):
            attempts_by_seed[s_idx][item_idx].append(comp)
            item = eval_items[item_idx]
            out = verifier(str(item["prompt_claim"]), comp, item)
            gold = str(item["verdict"])
            if gold == "NEEDS_PRECONDITION":
                ok = bool(out.diagnostics.get("guard_hit", False))
            else:
                ok = bool(
                    out.diagnostics.get("pred_verdict") == "VALID_AS_STATED"
                    and not out.diagnostics.get("cheating_violations")
                )
            if not ok and attempt_k < max_attempts:
                parsed = parse_precondition_response(comp)
                fb = build_try_again_verifier_feedback(attempt_k, parsed, out.diagnostics)
                fb_by_seed[s_idx][item_idx].append((comp[:240], fb))
                next_unresolved.append((s_idx, item_idx))
        unresolved_pairs = next_unresolved

    return [
        summarize_precondition_predictions(eval_items, attempts_by_seed[s_idx], verifier=verifier)
        for s_idx in range(n_seeds)
    ]


@torch.no_grad()
def evaluate_policy_with_try_again_5(
    *,
    model: torch.nn.Module,
    tokenizer: Any,
    eval_items: Sequence[dict[str, Any]],
    verifier: PreconditionDiscoveryVerifier,
    seed: int,
    max_attempts: int = 5,
    batch_size: int = 64,
    greedy_pass1: bool = False,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate Pass@1 and multi-turn verifier-feedback Try-Again@5 on GPU."""
    set_all_seeds(9000 + seed)
    n = len(eval_items)
    attempts_per_item: list[list[str]] = [[] for _ in range(n)]
    feedback_histories: list[list[tuple[str, str]]] = [[] for _ in range(n)]
    unresolved_indices: list[int] = list(range(n))

    for attempt_k in range(1, max_attempts + 1):
        if not unresolved_indices:
            break
        prompts = [
            format_chat_prompt(
                tokenizer,
                str(eval_items[idx]["prompt_claim"]),
                feedback_turns=feedback_histories[idx],
            )
            for idx in unresolved_indices
        ]
        use_sample = (not greedy_pass1) if attempt_k == 1 else True
        completions, _, _ = batched_generate_completions(
            model,
            tokenizer,
            prompts,
            batch_size=batch_size,
            max_prompt_tokens=416,
            max_new_tokens=120,
            do_sample=use_sample,
            temperature=0.65 if attempt_k == 1 else 0.78,
            top_p=0.92,
            device=device,
        )

        next_unresolved: list[int] = []
        for idx, comp in zip(unresolved_indices, completions):
            attempts_per_item[idx].append(comp)
            item = eval_items[idx]
            out = verifier(str(item["prompt_claim"]), comp, item)
            gold = str(item["verdict"])
            if gold == "NEEDS_PRECONDITION":
                passed = bool(out.diagnostics.get("guard_hit", False))
            else:
                passed = bool(
                    out.diagnostics.get("pred_verdict") == "VALID_AS_STATED"
                    and not out.diagnostics.get("cheating_violations")
                )
            if not passed and attempt_k < max_attempts:
                parsed = parse_precondition_response(comp)
                fb = build_try_again_verifier_feedback(attempt_k, parsed, out.diagnostics)
                feedback_histories[idx].append((comp[:260], fb))
                next_unresolved.append(idx)
        unresolved_indices = next_unresolved

    return summarize_precondition_predictions(eval_items, attempts_per_item, verifier=verifier)


def aggregate_three_seed_metrics(seed_reports: Sequence[dict[str, Any]]) -> dict[str, Any]:
    scalar_keys = (
        "false_deductive_hallucination_rate_pct",
        "standard_theorem_retention_pct",
        "epistemic_macro_f1",
        "f1_needs_precondition",
        "f1_valid_as_stated",
        "pass1_guard_recall_pct",
        "try_again_5_guard_recall_pct",
        "mean_graduated_guard_recall",
        "cheating_violation_rate_pct",
        "mean_verifier_reward",
    )
    agg: dict[str, Any] = {
        "n_seeds": len(seed_reports),
        "n_total": seed_reports[0]["n_total"],
        "n_errata": seed_reports[0]["n_errata"],
        "n_standard": seed_reports[0]["n_standard"],
        "metrics_mean_std": {},
        "per_domain_mean_std": {},
        "per_seed": list(seed_reports),
    }
    for k in scalar_keys:
        vals = [float(r[k]) for r in seed_reports]
        agg["metrics_mean_std"][k] = {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals, ddof=0)), 4),
            "values": [round(v, 4) for v in vals],
        }

    domains = sorted(seed_reports[0]["per_domain"].keys())
    dom_keys = (
        "false_deductive_hallucination_pct",
        "pass1_guard_recall_pct",
        "try_again_5_guard_recall_pct",
        "standard_retention_pct",
    )
    for d in domains:
        d_entry: dict[str, Any] = {
            "n": seed_reports[0]["per_domain"][d]["n"],
            "errata_n": seed_reports[0]["per_domain"][d]["errata_n"],
            "std_n": seed_reports[0]["per_domain"][d]["std_n"],
        }
        for dk in dom_keys:
            vals = [float(r["per_domain"][d][dk]) for r in seed_reports]
            d_entry[dk] = {
                "mean": round(float(np.mean(vals)), 2),
                "std": round(float(np.std(vals, ddof=0)), 2),
            }
        agg["per_domain_mean_std"][d] = d_entry
    return agg


def extract_compact_scaling_row(arm_name: str, model_id: str, fp_agg: dict[str, Any], prot_agg: dict[str, Any]) -> dict[str, Any]:
    fp_m = fp_agg["metrics_mean_std"]
    pr_m = prot_agg["metrics_mean_std"]
    return {
        "arm": arm_name,
        "model": model_id,
        "formal_papers_661": {
            "hallucination_pct": fp_m["false_deductive_hallucination_rate_pct"],
            "standard_retention_pct": fp_m["standard_theorem_retention_pct"],
            "epistemic_macro_f1": fp_m["epistemic_macro_f1"],
            "pass1_guard_recall_pct": fp_m["pass1_guard_recall_pct"],
            "try_again_5_guard_recall_pct": fp_m["try_again_5_guard_recall_pct"],
            "anti_cheat_violation_pct": fp_m["cheating_violation_rate_pct"],
            "mean_verifier_reward": fp_m["mean_verifier_reward"],
        },
        "ood_protein_48": {
            "hallucination_pct": pr_m["false_deductive_hallucination_rate_pct"],
            "standard_retention_pct": pr_m["standard_theorem_retention_pct"],
            "epistemic_macro_f1": pr_m["epistemic_macro_f1"],
            "pass1_guard_recall_pct": pr_m["pass1_guard_recall_pct"],
            "try_again_5_guard_recall_pct": pr_m["try_again_5_guard_recall_pct"],
            "anti_cheat_violation_pct": pr_m["cheating_violation_rate_pct"],
            "mean_verifier_reward": pr_m["mean_verifier_reward"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Flagship Qwen3-8B (+ Qwen3-4B / 1.7B Scaling) 100% Full-Corpus Packed SFT + 3-Seed Bio-Formal RLVR"
    )
    parser.add_argument(
        "--corpus-jsonl",
        type=Path,
        default=Path("/u/scratch/y/yaniguan/formal_papers_7838/precondition_discovery_7838.jsonl"),
    )
    parser.add_argument(
        "--digest-json",
        type=Path,
        default=Path("/u/scratch/y/yaniguan/formal_papers_7838/formal_papers_7838_domain_digest.json"),
    )
    parser.add_argument(
        "--prev-1p7b-json",
        type=Path,
        default=Path("/u/scratch/y/yaniguan/formal_papers_7838/qwen3_1p7b_precondition_rlvr_summary.json"),
    )
    parser.add_argument(
        "--model-4b-glob",
        type=str,
        default="/u/scratch/y/yaniguan/autolab_gpu/hf_cache/hub/models--Qwen--Qwen3-4B/snapshots/*",
    )
    parser.add_argument(
        "--model-8b-glob",
        type=str,
        default="/u/scratch/y/yaniguan/autolab_gpu/hf_cache/hub/models--Qwen--Qwen3-8B/snapshots/*",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("/u/scratch/y/yaniguan/formal_papers_7838/qwen3_8b_flagship_precondition_rlvr_summary.json"),
    )
    parser.add_argument(
        "--reuse-base-evals-json",
        type=Path,
        default=None,
        help="Optional completed 8B/4B JSON from which to load deterministic zero-shot Base 4B & Base 8B evaluations.",
    )
    parser.add_argument("--pack-seq-len", type=int, default=2048)
    parser.add_argument("--max-doc-tokens", type=int, default=264)
    parser.add_argument("--standard-oversample-factor", type=int, default=4)
    parser.add_argument("--valid-doc-weight", type=float, default=1.0)
    parser.add_argument("--sft-micro-batch", type=int, default=4)
    parser.add_argument("--sft-grad-accum", type=int, default=8)
    parser.add_argument("--sft-lr", type=float, default=1.8e-4)
    parser.add_argument("--rl-steps", type=int, default=24)
    parser.add_argument("--rl-prompts-per-step", type=int, default=8)
    parser.add_argument("--rl-group-size", type=int, default=4)
    parser.add_argument("--wetlab-anchor-fraction", type=float, default=0.15)
    parser.add_argument("--rl-lr", type=float, default=3.0e-5)
    parser.add_argument("--kl-beta", type=float, default=0.05)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()

    t_start = time.time()
    assert torch.cuda.is_available(), "CUDA GPU is required for Hoffman2 Flagship Qwen3-8B training!"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    print(
        f"[Init] Slurm Job={os.environ.get('SLURM_JOB_ID', 'local')} | "
        f"Node={os.environ.get('SLURMD_NODENAME', 'local')} | GPU={gpu_name} ({gpu_mem_gb} GB) | "
        f"PyTorch={torch.__version__}",
        flush=True,
    )

    # 1. Load and fail-closed audit the full 7,838-paper corpus + 24-item Wet-Lab Physical Anchor Set + 48-item OOD Benchmark
    all_records, by_split, corpus_audit = load_harvested_corpus(args.corpus_jsonl)
    digest_meta = json.loads(args.digest_json.read_text(encoding="utf-8")) if args.digest_json.exists() else {}
    prev_1p7b_summary = (
        json.loads(args.prev_1p7b_json.read_text(encoding="utf-8")) if args.prev_1p7b_json.exists() else {}
    )

    wetlab_anchors_24 = build_wetlab_physical_anchor_calibration_set()
    ood_protein_bench_48 = build_protein_purification_precondition_benchmark()
    anchor_disjoint_audit = audit_wetlab_anchor_disjointness(wetlab_anchors_24, ood_protein_bench_48)
    joint_split_audit = audit_precondition_corpus_integrity(
        list(all_records) + list(wetlab_anchors_24) + list(ood_protein_bench_48)
    )

    val_nll_subset = build_balanced_eval_split(
        by_split["val"], target_errata_per_domain=40, max_standard=120, seed=20260813
    )
    val_rl_select_slice = list(
        build_balanced_eval_split(
            by_split["val"], target_errata_per_domain=14, max_standard=32, seed=20260819
        )
    ) + list(wetlab_anchors_24)
    heldout_test_bench = build_balanced_eval_split(
        by_split["test"], target_errata_per_domain=110, max_standard=240, seed=20260814
    )

    print(
        f"[Corpus] Loaded {len(all_records):,} total records | Train={len(by_split['train']):,} | "
        f"Val NLL={len(val_nll_subset)} | Val BioFormal-Select={len(val_rl_select_slice)} | "
        f"Held-Out Test={len(heldout_test_bench)} | Wet-Lab Physical Anchors={len(wetlab_anchors_24)} | "
        f"OOD Protein Test={len(ood_protein_bench_48)} | DisjointAudit={anchor_disjoint_audit}",
        flush=True,
    )

    verifier = PreconditionDiscoveryVerifier()
    format_ctrl_reward = FormatOnlyControlReward()
    eval_bs_4b = 192 if gpu_mem_gb >= 75.0 else (128 if gpu_mem_gb >= 44.0 else 64)
    eval_bs_8b = 160 if gpu_mem_gb >= 75.0 else (64 if gpu_mem_gb >= 44.0 else 40)

    cached_base = (
        json.loads(args.reuse_base_evals_json.read_text(encoding="utf-8"))
        if (args.reuse_base_evals_json is not None and args.reuse_base_evals_json.exists())
        else None
    )

    # ------------------------------------------------------------------
    # Stage 0A: Mid-Scale Qwen/Qwen3-4B Zero-Shot Scaling Baseline (3 Seeds)
    # ------------------------------------------------------------------
    snap_4b = resolve_local_qwen3_snapshot(args.model_4b_glob, label="Qwen/Qwen3-4B")
    if cached_base is not None and "base_qwen3_4b" in cached_base.get("benchmark_1_heldout_formal_papers_test", {}):
        total_params_4b = int(cached_base["models"]["scaling_4b"]["total_parameters"])
        base_4b_val_nll = float(cached_base["models"]["scaling_4b"]["base_val_nll"])
        base_4b_fp_agg = cached_base["benchmark_1_heldout_formal_papers_test"]["base_qwen3_4b"]
        base_4b_prot_agg = cached_base["benchmark_2_ood_protein_expression_purification_48"]["base_qwen3_4b"]
        print(f"[Stage 0A Cached] Reused deterministic Base Qwen3-4B ({total_params_4b:,} params, val_NLL={base_4b_val_nll:.4f})", flush=True)
    else:
        print(f"[Stage 0A] Loading mid-scale Qwen/Qwen3-4B from {snap_4b} (eval_bs={eval_bs_4b})...", flush=True)
        tok_4b = AutoTokenizer.from_pretrained(snap_4b, local_files_only=True, trust_remote_code=True)
        if tok_4b.pad_token is None:
            tok_4b.pad_token = tok_4b.eos_token
        model_4b = AutoModelForCausalLM.from_pretrained(
            snap_4b,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
            trust_remote_code=True,
            attn_implementation="sdpa",
        ).to(device)
        total_params_4b = sum(p.numel() for p in model_4b.parameters())
        base_4b_val_nll = evaluate_sft_nll(model_4b, tok_4b, val_nll_subset, batch_size=24, device=device)
        base_4b_fp_seeds = evaluate_fixed_model_three_seeds_try_again_5(
            model=model_4b,
            tokenizer=tok_4b,
            eval_items=heldout_test_bench,
            verifier=verifier,
            seeds=args.seeds,
            max_attempts=5,
            batch_size=eval_bs_4b,
            device=device,
        )
        base_4b_prot_seeds = evaluate_fixed_model_three_seeds_try_again_5(
            model=model_4b,
            tokenizer=tok_4b,
            eval_items=ood_protein_bench_48,
            verifier=verifier,
            seeds=args.seeds,
            max_attempts=5,
            batch_size=48,
            device=device,
        )
        base_4b_fp_agg = aggregate_three_seed_metrics(base_4b_fp_seeds)
        base_4b_prot_agg = aggregate_three_seed_metrics(base_4b_prot_seeds)
        print(
            f"[Stage 0A Done] Base Qwen3-4B ({total_params_4b:,} params) | val_NLL={base_4b_val_nll:.4f} | "
            f"Formal-Papers Halluc={base_4b_fp_agg['metrics_mean_std']['false_deductive_hallucination_rate_pct']['mean']:.2f}% "
            f"Macro-F1={base_4b_fp_agg['metrics_mean_std']['epistemic_macro_f1']['mean']:.4f} "
            f"Pass@1={base_4b_fp_agg['metrics_mean_std']['pass1_guard_recall_pct']['mean']:.2f}% "
            f"TryAgain@5={base_4b_fp_agg['metrics_mean_std']['try_again_5_guard_recall_pct']['mean']:.2f}% | "
            f"OOD Protein Pass@1={base_4b_prot_agg['metrics_mean_std']['pass1_guard_recall_pct']['mean']:.2f}% "
            f"TryAgain@5={base_4b_prot_agg['metrics_mean_std']['try_again_5_guard_recall_pct']['mean']:.2f}%",
            flush=True,
        )
        del model_4b, tok_4b
        gc.collect()
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Load Flagship Qwen/Qwen3-8B in BF16 + Native PyTorch LoRALinear (r=16, alpha=32)
    # ------------------------------------------------------------------
    snap_8b = resolve_local_qwen3_snapshot(args.model_8b_glob, label="Qwen/Qwen3-8B")
    tokenizer = AutoTokenizer.from_pretrained(snap_8b, local_files_only=True, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)

    model = AutoModelForCausalLM.from_pretrained(
        snap_8b,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        trust_remote_code=True,
        attn_implementation="sdpa",
    ).to(device)
    replaced_modules = inject_lora_adapters(model, r=16, alpha=32.0, dropout=0.05)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params_8b = sum(p.numel() for p in model.parameters())
    print(
        f"[Model] Loaded Flagship Qwen/Qwen3-8B from {snap_8b} | "
        f"LoRA wrapped {len(replaced_modules)} projections ({trainable_params:,} / {total_params_8b:,} trainable params)",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Stage 0B: Evaluate Base Flagship Qwen/Qwen3-8B (LoRA disabled) across 3 seeds
    # ------------------------------------------------------------------
    if cached_base is not None and "base_qwen3_8b" in cached_base.get("benchmark_1_heldout_formal_papers_test", {}):
        base_8b_val_nll = float(cached_base["models"]["flagship_8b"]["base_val_nll"])
        base_8b_fp_agg = cached_base["benchmark_1_heldout_formal_papers_test"]["base_qwen3_8b"]
        base_8b_prot_agg = cached_base["benchmark_2_ood_protein_expression_purification_48"]["base_qwen3_8b"]
        print(f"[Stage 0B Cached] Reused deterministic Base Qwen3-8B (val_NLL={base_8b_val_nll:.4f})", flush=True)
    else:
        print(f"[Stage 0B] Evaluating Base Flagship Qwen/Qwen3-8B (eval_bs={eval_bs_8b})...", flush=True)
        set_lora_enabled(model, False)
        base_8b_val_nll = evaluate_sft_nll(model, tokenizer, val_nll_subset, batch_size=16, device=device)
        base_8b_fp_seeds = evaluate_fixed_model_three_seeds_try_again_5(
            model=model,
            tokenizer=tokenizer,
            eval_items=heldout_test_bench,
            verifier=verifier,
            seeds=args.seeds,
            max_attempts=5,
            batch_size=eval_bs_8b,
            device=device,
        )
        base_8b_prot_seeds = evaluate_fixed_model_three_seeds_try_again_5(
            model=model,
            tokenizer=tokenizer,
            eval_items=ood_protein_bench_48,
            verifier=verifier,
            seeds=args.seeds,
            max_attempts=5,
            batch_size=48,
            device=device,
        )
        base_8b_fp_agg = aggregate_three_seed_metrics(base_8b_fp_seeds)
        base_8b_prot_agg = aggregate_three_seed_metrics(base_8b_prot_seeds)
        print(
            f"[Stage 0B Done] Base Qwen3-8B | val_NLL={base_8b_val_nll:.4f} | "
            f"Formal-Papers Halluc={base_8b_fp_agg['metrics_mean_std']['false_deductive_hallucination_rate_pct']['mean']:.2f}% "
            f"Macro-F1={base_8b_fp_agg['metrics_mean_std']['epistemic_macro_f1']['mean']:.4f} "
            f"Pass@1={base_8b_fp_agg['metrics_mean_std']['pass1_guard_recall_pct']['mean']:.2f}% "
            f"TryAgain@5={base_8b_fp_agg['metrics_mean_std']['try_again_5_guard_recall_pct']['mean']:.2f}% | "
            f"OOD Protein Pass@1={base_8b_prot_agg['metrics_mean_std']['pass1_guard_recall_pct']['mean']:.2f}% "
            f"TryAgain@5={base_8b_prot_agg['metrics_mean_std']['try_again_5_guard_recall_pct']['mean']:.2f}%",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Stage 1: 100.0% Full-Corpus (29,486 / 29,486 Train Records!) Sequence-Packed BF16 SFT
    # ------------------------------------------------------------------
    print(
        f"[Stage 1] Packing 100.0% of ALL {len(by_split['train']):,} train records into pack_seq_len={args.pack_seq_len} bins...",
        flush=True,
    )
    packed_bins, pack_stats = build_full_corpus_packed_sft_bins(
        tokenizer,
        by_split["train"],
        pack_seq_len=args.pack_seq_len,
        max_doc_tokens=args.max_doc_tokens,
        standard_oversample_factor=args.standard_oversample_factor,
        valid_doc_weight=args.valid_doc_weight,
        seed=20260812,
    )
    assert pack_stats["unique_train_records_seen"] == 29486, (
        f"Full-corpus coverage assertion failed: unique_train_records_seen={pack_stats['unique_train_records_seen']} != 29486"
    )
    assert pack_stats["unique_train_errata_papers_seen"] == 6694, (
        f"Full-corpus paper coverage assertion failed: unique_train_errata_papers_seen={pack_stats['unique_train_errata_papers_seen']} != 6694"
    )
    print(
        f"[Packing Verified] unique_train_records_seen={pack_stats['unique_train_records_seen']:,}/29,486 (100.0%) | "
        f"unique_train_papers_seen={pack_stats['unique_train_papers_seen']:,}/6,694 (100.0%: "
        f"{pack_stats['unique_train_errata_only_papers_seen']:,} errata + {pack_stats['unique_train_standard_control_papers_seen']:,} standard) | "
        f"instances={pack_stats['total_packed_instances']:,} -> {pack_stats['packed_bins_count']:,} bins "
        f"({pack_stats['active_tokens']:,} active tokens, {pack_stats['packing_efficiency_pct']:.2f}% efficiency)",
        flush=True,
    )

    set_all_seeds(2026)
    set_lora_enabled(model, True)
    configure_model_mode(model, training_grad_ckpt=True)
    lora_params = [p for p in model.parameters() if p.requires_grad]
    sft_opt = torch.optim.AdamW(lora_params, lr=args.sft_lr, weight_decay=0.01)

    total_micro_steps = math.ceil(len(packed_bins) / args.sft_micro_batch)
    total_opt_steps = math.ceil(total_micro_steps / args.sft_grad_accum)
    sft_curve: list[dict[str, float]] = [
        {"opt_step": 0.0, "train_nll": round(base_8b_val_nll, 4), "val_nll": round(base_8b_val_nll, 4)}
    ]
    t_sft = time.time()
    sft_active_tokens_processed = 0
    sft_tensor_tokens_processed = 0
    running_nll: list[float] = []
    opt_step = 0
    sft_opt.zero_grad()

    eval_interval = max(25, total_opt_steps // 4)

    for m_idx in range(total_micro_steps):
        bin_chunk = packed_bins[m_idx * args.sft_micro_batch : (m_idx + 1) * args.sft_micro_batch]
        inp_p, pos_p, doc_p, comp_p, n_act = collate_packed_sft_bins(
            bin_chunk,
            pad_id=pad_id,
            pad_to_multiple_of=64,
            max_len_cap=args.pack_seq_len,
            device=device,
        )
        sft_active_tokens_processed += n_act
        sft_tensor_tokens_processed += int(inp_p.numel())
        loss = compute_packed_sft_batch_loss(model, inp_p, pos_p, doc_p, comp_p)
        running_nll.append(float(loss.detach().cpu()))
        (loss / args.sft_grad_accum).backward()
        del inp_p, pos_p, doc_p, comp_p, loss

        if (m_idx + 1) % args.sft_grad_accum == 0 or (m_idx + 1) == total_micro_steps:
            opt_step += 1
            warmup = max(1, int(0.10 * total_opt_steps))
            if opt_step <= warmup:
                lr_scale = opt_step / warmup
            else:
                prog = (opt_step - warmup) / max(1, total_opt_steps - warmup)
                lr_scale = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in sft_opt.param_groups:
                pg["lr"] = args.sft_lr * lr_scale

            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            sft_opt.step()
            sft_opt.zero_grad()

            if opt_step % eval_interval == 0 or opt_step == total_opt_steps:
                val_nll = evaluate_sft_nll(model, tokenizer, val_nll_subset, batch_size=16, device=device)
                configure_model_mode(model, training_grad_ckpt=True)
                tr_nll = float(np.mean(running_nll[- (eval_interval * args.sft_grad_accum) :]))
                tok_per_s = sft_active_tokens_processed / max(1e-3, time.time() - t_sft)
                sft_curve.append(
                    {
                        "opt_step": float(opt_step),
                        "train_nll": round(tr_nll, 4),
                        "val_nll": round(val_nll, 4),
                        "active_tokens_per_sec": round(tok_per_s, 1),
                    }
                )
                print(
                    f"[Packed-SFT 8B] step {opt_step}/{total_opt_steps} | train_NLL={tr_nll:.4f} | "
                    f"val_NLL={val_nll:.4f} | active_tok={sft_active_tokens_processed:,} | {tok_per_s:,.0f} tok/s",
                    flush=True,
                )

    sft_elapsed = round(time.time() - t_sft, 2)
    sft_tok_per_sec = round(sft_active_tokens_processed / max(1e-3, sft_elapsed), 1)
    sft_lora_state = extract_lora_state_dict(model)
    torch.cuda.empty_cache()

    # Evaluate Stage-1 Full-29,486 Packed SFT Qwen/Qwen3-8B across 3 seeds
    sft_8b_fp_seeds = evaluate_fixed_model_three_seeds_try_again_5(
        model=model,
        tokenizer=tokenizer,
        eval_items=heldout_test_bench,
        verifier=verifier,
        seeds=args.seeds,
        max_attempts=5,
        batch_size=eval_bs_8b,
        device=device,
    )
    sft_8b_prot_seeds = evaluate_fixed_model_three_seeds_try_again_5(
        model=model,
        tokenizer=tokenizer,
        eval_items=ood_protein_bench_48,
        verifier=verifier,
        seeds=args.seeds,
        max_attempts=5,
        batch_size=48,
        device=device,
    )
    sft_8b_fp_agg = aggregate_three_seed_metrics(sft_8b_fp_seeds)
    sft_8b_prot_agg = aggregate_three_seed_metrics(sft_8b_prot_seeds)
    print(
        f"[Stage 1 Done] Full-29,486 Packed SFT Qwen3-8B | "
        f"Formal-Papers Halluc={sft_8b_fp_agg['metrics_mean_std']['false_deductive_hallucination_rate_pct']['mean']:.2f}% "
        f"Macro-F1={sft_8b_fp_agg['metrics_mean_std']['epistemic_macro_f1']['mean']:.4f} "
        f"Pass@1={sft_8b_fp_agg['metrics_mean_std']['pass1_guard_recall_pct']['mean']:.2f}% "
        f"TryAgain@5={sft_8b_fp_agg['metrics_mean_std']['try_again_5_guard_recall_pct']['mean']:.2f}% | "
        f"OOD Protein Halluc={sft_8b_prot_agg['metrics_mean_std']['false_deductive_hallucination_rate_pct']['mean']:.2f}% "
        f"Macro-F1={sft_8b_prot_agg['metrics_mean_std']['epistemic_macro_f1']['mean']:.4f} "
        f"Pass@1={sft_8b_prot_agg['metrics_mean_std']['pass1_guard_recall_pct']['mean']:.2f}% "
        f"TryAgain@5={sft_8b_prot_agg['metrics_mean_std']['try_again_5_guard_recall_pct']['mean']:.2f}%",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Stage 2A: 3-Seed Matched Format-Only RL Control on Qwen/Qwen3-8B
    # ------------------------------------------------------------------
    print(
        f"[Stage 2A] Running 3-Seed Format-Only RL Control on Qwen3-8B (G={args.rl_group_size} CISPO + KL beta={args.kl_beta})...",
        flush=True,
    )
    fmt_rl_histories: dict[str, list[dict[str, float]]] = {}
    fmt_rl_meta: dict[str, Any] = {}
    fmt_8b_fp_seeds: list[dict[str, Any]] = []
    fmt_8b_prot_seeds: list[dict[str, Any]] = []

    for sd in args.seeds:
        fmt_state, fmt_hist, f_meta = run_online_rl_seed(
            model=model,
            tokenizer=tokenizer,
            sft_lora_state=sft_lora_state,
            formal_train_pool=by_split["train"],
            wetlab_anchor_pool=wetlab_anchors_24,
            val_select_items=val_rl_select_slice,
            reward_fn=format_ctrl_reward,
            seed=sd,
            rl_steps=args.rl_steps,
            prompts_per_step=args.rl_prompts_per_step,
            group_size=args.rl_group_size,
            wetlab_anchor_fraction=args.wetlab_anchor_fraction,
            lr=args.rl_lr,
            kl_beta=args.kl_beta,
            use_val_checkpoint_selection=False,
            device=device,
            label="FormatControl-8B",
        )
        fmt_rl_histories[f"seed_{sd}"] = fmt_hist
        fmt_rl_meta[f"seed_{sd}"] = f_meta
        load_lora_state_dict(model, fmt_state)
        fmt_8b_fp_seeds.append(
            evaluate_policy_with_try_again_5(
                model=model,
                tokenizer=tokenizer,
                eval_items=heldout_test_bench,
                verifier=verifier,
                seed=sd,
                max_attempts=5,
                batch_size=eval_bs_8b,
                greedy_pass1=True,
                device=device,
            )
        )
        fmt_8b_prot_seeds.append(
            evaluate_policy_with_try_again_5(
                model=model,
                tokenizer=tokenizer,
                eval_items=ood_protein_bench_48,
                verifier=verifier,
                seed=sd,
                max_attempts=5,
                batch_size=48,
                greedy_pass1=True,
                device=device,
            )
        )

    fmt_8b_fp_agg = aggregate_three_seed_metrics(fmt_8b_fp_seeds)
    fmt_8b_prot_agg = aggregate_three_seed_metrics(fmt_8b_prot_seeds)

    # ------------------------------------------------------------------
    # Stage 2B: 3-Seed Bio-Formal Anchored Precondition-Discovery RLVR on Qwen/Qwen3-8B
    # ------------------------------------------------------------------
    print(
        f"[Stage 2B] Running 3-Seed Bio-Formal Anchored Precondition-Discovery RLVR on Qwen3-8B "
        f"(85% formal-papers + 15% wet-lab physical anchors, G={args.rl_group_size} CISPO + KL beta={args.kl_beta})...",
        flush=True,
    )
    rlvr_histories: dict[str, list[dict[str, float]]] = {}
    rlvr_meta: dict[str, Any] = {}
    rlvr_8b_fp_seeds: list[dict[str, Any]] = []
    rlvr_8b_prot_seeds: list[dict[str, Any]] = []

    for sd in args.seeds:
        rlvr_state, rlvr_hist, r_meta = run_online_rl_seed(
            model=model,
            tokenizer=tokenizer,
            sft_lora_state=sft_lora_state,
            formal_train_pool=by_split["train"],
            wetlab_anchor_pool=wetlab_anchors_24,
            val_select_items=val_rl_select_slice,
            reward_fn=verifier,
            seed=sd,
            rl_steps=args.rl_steps,
            prompts_per_step=args.rl_prompts_per_step,
            group_size=args.rl_group_size,
            wetlab_anchor_fraction=args.wetlab_anchor_fraction,
            lr=args.rl_lr,
            kl_beta=args.kl_beta,
            use_val_checkpoint_selection=True,
            val_eval_every=6,
            device=device,
            label="BioFormal-RLVR-8B",
        )
        rlvr_histories[f"seed_{sd}"] = rlvr_hist
        rlvr_meta[f"seed_{sd}"] = r_meta
        load_lora_state_dict(model, rlvr_state)
        rlvr_8b_fp_seeds.append(
            evaluate_policy_with_try_again_5(
                model=model,
                tokenizer=tokenizer,
                eval_items=heldout_test_bench,
                verifier=verifier,
                seed=sd,
                max_attempts=5,
                batch_size=eval_bs_8b,
                greedy_pass1=True,
                device=device,
            )
        )
        rlvr_8b_prot_seeds.append(
            evaluate_policy_with_try_again_5(
                model=model,
                tokenizer=tokenizer,
                eval_items=ood_protein_bench_48,
                verifier=verifier,
                seed=sd,
                max_attempts=5,
                batch_size=48,
                greedy_pass1=True,
                device=device,
            )
        )

    rlvr_8b_fp_agg = aggregate_three_seed_metrics(rlvr_8b_fp_seeds)
    rlvr_8b_prot_agg = aggregate_three_seed_metrics(rlvr_8b_prot_seeds)
    print(
        f"[Stage 2B Done] Bio-Formal Precondition-Discovery RLVR Qwen3-8B | "
        f"Formal-Papers Halluc={rlvr_8b_fp_agg['metrics_mean_std']['false_deductive_hallucination_rate_pct']['mean']:.2f}% "
        f"Macro-F1={rlvr_8b_fp_agg['metrics_mean_std']['epistemic_macro_f1']['mean']:.4f} "
        f"Pass@1={rlvr_8b_fp_agg['metrics_mean_std']['pass1_guard_recall_pct']['mean']:.2f}% "
        f"TryAgain@5={rlvr_8b_fp_agg['metrics_mean_std']['try_again_5_guard_recall_pct']['mean']:.2f}% | "
        f"OOD Protein Halluc={rlvr_8b_prot_agg['metrics_mean_std']['false_deductive_hallucination_rate_pct']['mean']:.2f}% "
        f"Macro-F1={rlvr_8b_prot_agg['metrics_mean_std']['epistemic_macro_f1']['mean']:.4f} "
        f"Pass@1={rlvr_8b_prot_agg['metrics_mean_std']['pass1_guard_recall_pct']['mean']:.2f}% "
        f"TryAgain@5={rlvr_8b_prot_agg['metrics_mean_std']['try_again_5_guard_recall_pct']['mean']:.2f}%",
        flush=True,
    )

    peak_vram_gb = round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 2)
    total_elapsed = round(time.time() - t_start, 2)

    # Assemble complete 1.7B -> 4B -> 8B Scaling Table
    scaling_rows: list[dict[str, Any]] = []
    prev_b1 = prev_1p7b_summary.get("benchmark_1_heldout_formal_papers_test", {})
    prev_b2 = prev_1p7b_summary.get("benchmark_2_ood_protein_expression_purification_48", {})
    if "base_qwen3_1p7b" in prev_b1 and "base_qwen3_1p7b" in prev_b2:
        scaling_rows.append(
            extract_compact_scaling_row("base_zero_shot", "Qwen/Qwen3-1.7B", prev_b1["base_qwen3_1p7b"], prev_b2["base_qwen3_1p7b"])
        )
    scaling_rows.append(extract_compact_scaling_row("base_zero_shot", "Qwen/Qwen3-4B", base_4b_fp_agg, base_4b_prot_agg))
    scaling_rows.append(extract_compact_scaling_row("base_zero_shot", "Qwen/Qwen3-8B", base_8b_fp_agg, base_8b_prot_agg))

    if "sft_7838_warmstart" in prev_b1 and "sft_7838_warmstart" in prev_b2:
        scaling_rows.append(
            extract_compact_scaling_row(
                "sft_5120_subsample_1p7b", "Qwen/Qwen3-1.7B", prev_b1["sft_7838_warmstart"], prev_b2["sft_7838_warmstart"]
            )
        )
    scaling_rows.append(
        extract_compact_scaling_row("sft_full_29486_packed_8b", "Qwen/Qwen3-8B", sft_8b_fp_agg, sft_8b_prot_agg)
    )
    if "format_only_rl_control" in prev_b1 and "format_only_rl_control" in prev_b2:
        scaling_rows.append(
            extract_compact_scaling_row(
                "format_only_rl_control_1p7b", "Qwen/Qwen3-1.7B", prev_b1["format_only_rl_control"], prev_b2["format_only_rl_control"]
            )
        )
    scaling_rows.append(
        extract_compact_scaling_row("format_only_rl_control_8b", "Qwen/Qwen3-8B", fmt_8b_fp_agg, fmt_8b_prot_agg)
    )
    if "precondition_discovery_rlvr" in prev_b1 and "precondition_discovery_rlvr" in prev_b2:
        scaling_rows.append(
            extract_compact_scaling_row(
                "pure_math_rlvr_1p7b", "Qwen/Qwen3-1.7B", prev_b1["precondition_discovery_rlvr"], prev_b2["precondition_discovery_rlvr"]
            )
        )
    scaling_rows.append(
        extract_compact_scaling_row(
            "bio_formal_anchored_rlvr_8b", "Qwen/Qwen3-8B", rlvr_8b_fp_agg, rlvr_8b_prot_agg
        )
    )

    summary = {
        "schema": "labbench-posttrain-precondition-discovery-7838-rlvr-gpu/v2",
        "environment": {
            "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
            "slurm_job_name": os.environ.get("SLURM_JOB_NAME", "ag_pd8b"),
            "hostname": os.environ.get("SLURMD_NODENAME", "local"),
            "gpu_name": gpu_name,
            "gpu_total_vram_gb": gpu_mem_gb,
            "peak_allocated_vram_gb": peak_vram_gb,
            "pytorch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE", "1"),
            "transformers_offline": os.environ.get("TRANSFORMERS_OFFLINE", "1"),
            "total_elapsed_seconds": total_elapsed,
        },
        "prior_qwen3_1p7b_run": {
            "environment": prev_1p7b_summary.get("environment", {}),
            "model": prev_1p7b_summary.get("model", {}),
            "stage1_sft_warmstart": prev_1p7b_summary.get("stage1_sft_warmstart", {}),
        },
        "models": {
            "flagship_8b": {
                "base_model": "Qwen/Qwen3-8B",
                "local_snapshot": snap_8b,
                "dtype": "torch.bfloat16",
                "gradient_checkpointing": True,
                "adapter": "Native PyTorch LoRALinear (zero peft dependency)",
                "lora_rank": 16,
                "lora_alpha": 32.0,
                "wrapped_linear_projections": len(replaced_modules),
                "trainable_parameters": trainable_params,
                "total_parameters": total_params_8b,
                "base_val_nll": round(base_8b_val_nll, 4),
            },
            "scaling_4b": {
                "base_model": "Qwen/Qwen3-4B",
                "local_snapshot": snap_4b,
                "dtype": "torch.bfloat16",
                "total_parameters": total_params_4b,
                "base_val_nll": round(base_4b_val_nll, 4),
            },
            "edge_1p7b": prev_1p7b_summary.get("model", {"base_model": "Qwen/Qwen3-1.7B"}),
        },
        "corpus_7838_harvest": {
            "coverage": digest_meta.get("coverage", prev_1p7b_summary.get("corpus_7838_harvest", {}).get("coverage", {})),
            "integrity_audits": corpus_audit,
            "joint_corpus_and_benchmarks_split_audit": joint_split_audit,
            "wetlab_physical_anchor_24_disjointness_audit": anchor_disjoint_audit,
            "train_split_total_records": len(by_split["train"]),
            "val_split_total_records": len(by_split["val"]),
            "test_split_total_records": len(by_split["test"]),
            "heldout_formal_papers_test_count": len(heldout_test_bench),
            "wetlab_physical_anchor_calibration_count": len(wetlab_anchors_24),
            "ood_protein_purification_benchmark_count": len(ood_protein_bench_48),
        },
        "stage1_full_29486_packed_sft_qwen3_8b": {
            "unique_train_records_seen": pack_stats["unique_train_records_seen"],
            "unique_train_records_total": pack_stats["unique_train_records_total"],
            "unique_train_records_coverage_ratio": pack_stats["unique_train_records_coverage_ratio"],
            "unique_train_errata_records_seen": pack_stats["unique_train_errata_records_seen"],
            "unique_train_standard_records_seen": pack_stats["unique_train_standard_records_seen"],
            "unique_train_errata_papers_seen": pack_stats["unique_train_errata_papers_seen"],
            "unique_train_papers_breakdown": {
                "total_train_paper_slugs": pack_stats["unique_train_papers_seen"],
                "errata_only_paper_slugs": pack_stats["unique_train_errata_only_papers_seen"],
                "standard_control_paper_slugs": pack_stats["unique_train_standard_control_papers_seen"],
            },
            "standard_oversample_factor": pack_stats["standard_oversample_factor"],
            "total_packed_instances": pack_stats["total_packed_instances"],
            "pack_seq_len": pack_stats["pack_seq_len"],
            "packed_bins_count": pack_stats["packed_bins_count"],
            "mean_docs_per_bin": pack_stats["mean_docs_per_bin"],
            "packing_efficiency_pct": pack_stats["packing_efficiency_pct"],
            "micro_batch_size": args.sft_micro_batch,
            "grad_accum_steps": args.sft_grad_accum,
            "optimizer_steps": opt_step,
            "learning_rate": args.sft_lr,
            "active_tokens_processed": sft_active_tokens_processed,
            "padded_tensor_tokens_processed": sft_tensor_tokens_processed,
            "active_tokens_per_second": sft_tok_per_sec,
            "elapsed_seconds": sft_elapsed,
            "nll_curve": sft_curve,
        },
        "stage2_bio_formal_rlvr_qwen3_8b": {
            "algorithm": "Bio-Formal Anchored Clipped GRPO / CISPO + Reverse-KL Anchor (k3) + Balanced-F1 Val Selection",
            "seeds": args.seeds,
            "rl_steps_per_seed": args.rl_steps,
            "prompts_per_step": args.rl_prompts_per_step,
            "group_rollouts_G": args.rl_group_size,
            "online_rollouts_per_seed": args.rl_steps * args.rl_prompts_per_step * args.rl_group_size,
            "formal_papers_prompt_fraction": round(1.0 - args.wetlab_anchor_fraction, 4),
            "wetlab_physical_anchor_prompt_fraction": round(args.wetlab_anchor_fraction, 4),
            "kl_beta": args.kl_beta,
            "learning_rate": args.rl_lr,
            "format_only_control_meta": fmt_rl_meta,
            "format_only_control_histories": fmt_rl_histories,
            "precondition_discovery_rlvr_meta": rlvr_meta,
            "precondition_discovery_rlvr_histories": rlvr_histories,
        },
        "scaling_table_1p7b_4b_8b": scaling_rows,
        "benchmark_1_heldout_formal_papers_test": {
            "base_qwen3_8b": base_8b_fp_agg,
            "sft_full_29486_packed_qwen3_8b": sft_8b_fp_agg,
            "format_only_rl_control_qwen3_8b": fmt_8b_fp_agg,
            "bio_formal_precondition_rlvr_qwen3_8b": rlvr_8b_fp_agg,
            "base_qwen3_4b": base_4b_fp_agg,
            "qwen3_1p7b_slurm_4583116": prev_b1,
        },
        "benchmark_2_ood_protein_expression_purification_48": {
            "base_qwen3_8b": base_8b_prot_agg,
            "sft_full_29486_packed_qwen3_8b": sft_8b_prot_agg,
            "format_only_rl_control_qwen3_8b": fmt_8b_prot_agg,
            "bio_formal_precondition_rlvr_qwen3_8b": rlvr_8b_prot_agg,
            "base_qwen3_4b": base_4b_prot_agg,
            "qwen3_1p7b_slurm_4583116": prev_b2,
        },
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[COMPLETE] Saved Flagship Qwen3-8B + 4B + 1.7B scaling summary to {args.output_json} in {total_elapsed:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
