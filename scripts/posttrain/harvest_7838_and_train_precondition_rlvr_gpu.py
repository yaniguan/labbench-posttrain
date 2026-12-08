#!/usr/bin/env python3
"""Hoffman2 GPU Driver: Precondition-Discovery SFT -> 3-Seed Verifiable RLVR (GRPO/CISPO)
on Auto-Lab's primary scientific planning model ``Qwen/Qwen3-1.7B`` across all 7,838
harvested ``google-deepmind/formal-papers`` ``has_errata=1`` papers + ``standard`` controls.

Stages:
  Stage 1: Large-scale BF16 SFT warm-start on the harvested 7,838-paper ``train`` corpus
           (all 5 Auto-Lab scientific domains + clean ``standard`` ``VALID_AS_STATED`` controls),
           recording exact train/val NLL curves and token throughput.
  Stage 2: 3-Seed online ``G=4`` clipped GRPO/CISPO + Reverse-KL (``beta=0.04``) RLVR
           fine-tuning across Seeds ``0, 1, 2`` against ``PreconditionDiscoveryVerifier``
           plus matched 3-Seed ``FormatOnlyControlReward`` ablation.
  Stage 3: Held-out GPU evaluation (``Pass@1`` and multi-turn verifier-feedback ``Try-Again@5``)
           on:
             (1) Disjoint-``paper_slug`` ``formal-papers`` Held-Out Test Split (``n >= 600``
                 balanced across all 5 Auto-Lab scientific buckets + ``standard`` controls), and
             (2) Out-of-domain 48-item High-Throughput Protein Expression & Purification
                 Precondition Benchmark.
"""
from __future__ import annotations

import argparse
import collections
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
    PreconditionDiscoveryVerifier,
    audit_precondition_corpus_integrity,
    build_protein_purification_precondition_benchmark,
    build_try_again_verifier_feedback,
    compute_grpo_cispo_step_loss,
    compute_sft_batch_loss,
    extract_lora_state_dict,
    format_chat_prompt,
    format_precondition_sft_target,
    inject_lora_adapters,
    load_lora_state_dict,
    merged_lora_inference,
    parse_precondition_response,
    set_lora_enabled,
    summarize_precondition_predictions,
)


def resolve_local_qwen3_snapshot(cache_glob: str) -> str:
    matches = sorted(glob.glob(cache_glob))
    for cand in matches:
        p = Path(cand)
        if (p / "config.json").exists():
            return str(p)
    raise FileNotFoundError(f"No offline Qwen3-1.7B snapshot with config.json matched {cache_glob!r}")


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_harvested_corpus(jsonl_path: Path) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, Any]]:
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


def build_balanced_train_stream(
    train_records: Sequence[dict[str, Any]],
    *,
    total_examples: int,
    errata_fraction: float = 0.62,
    seed: int = 20260812,
) -> list[dict[str, Any]]:
    """Build a domain-stratified training stream covering diverse paper_slugs + calibrated controls."""
    rng = random.Random(seed)
    err_by_dom: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    std_pool: list[dict[str, Any]] = []

    # Group errata items by paper_slug first so every paper gets represented before multi-item papers repeat
    by_slug: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for rec in train_records:
        if rec["verdict"] == "NEEDS_PRECONDITION":
            by_slug[rec["paper_slug"]].append(rec)
        else:
            std_pool.append(rec)

    primary_err: list[dict[str, Any]] = []
    secondary_err: list[dict[str, Any]] = []
    for slug in sorted(by_slug.keys()):
        items = list(by_slug[slug])
        rng.shuffle(items)
        primary_err.append(items[0])
        secondary_err.extend(items[1:])
    for r in primary_err + secondary_err:
        err_by_dom[str(r["domain_bucket"])].append(r)

    n_err = int(round(total_examples * errata_fraction))
    n_std = total_examples - n_err

    # Allocate errata items across all 5 Auto-Lab domains with sqrt-tempered floor so small domains get strong weight
    doms = [d for d in AUTOLAB_5_DOMAINS if err_by_dom.get(d)]
    weights = {d: math.sqrt(len(err_by_dom[d])) for d in doms}
    w_sum = sum(weights.values())
    chosen_err: list[dict[str, Any]] = []
    for d in doms:
        pool = list(err_by_dom[d])
        rng.shuffle(pool)
        quota = max(80, int(round(n_err * (weights[d] / w_sum))))
        for i in range(quota):
            chosen_err.append(pool[i % len(pool)])
    rng.shuffle(chosen_err)
    chosen_err = chosen_err[:n_err]

    std_shuffled = list(std_pool)
    rng.shuffle(std_shuffled)
    chosen_std = [std_shuffled[i % len(std_shuffled)] for i in range(n_std)]

    combined = chosen_err + chosen_std
    rng.shuffle(combined)
    return combined


def build_balanced_eval_split(
    split_records: Sequence[dict[str, Any]],
    *,
    target_errata_per_domain: int = 88,
    max_standard: int = 240,
    seed: int = 20260812,
) -> list[dict[str, Any]]:
    """Construct a balanced >= 600-item held-out evaluation benchmark across all 5 Auto-Lab domains."""
    rng = random.Random(seed)
    err_by_dom: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    std_by_dom: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for rec in split_records:
        if rec["verdict"] == "NEEDS_PRECONDITION":
            err_by_dom[str(rec["domain_bucket"])].append(rec)
        else:
            std_by_dom[str(rec["domain_bucket"])].append(rec)

    selected: list[dict[str, Any]] = []
    # Keep 1 item per paper_slug first for maximum paper diversity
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


def tokenize_sft_batch(
    tokenizer: Any,
    batch_records: Sequence[dict[str, Any]],
    *,
    max_seq_len: int = 448,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Right-padded prompt + completion batch with exact completion_mask."""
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
        max_p = max(32, max_seq_len - len(c_ids))
        if len(p_ids) > max_p:
            p_ids = p_ids[:max_p]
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
    model.eval()
    losses: list[float] = []
    for start in range(0, len(val_records), batch_size):
        chunk = val_records[start : start + batch_size]
        inp, attn, comp, _ = tokenize_sft_batch(tokenizer, chunk, max_seq_len=max_seq_len, device=device)
        loss = compute_sft_batch_loss(model, inp, attn, comp)
        losses.append(float(loss.detach().cpu()))
    if was_training:
        model.train()
    return float(np.mean(losses)) if losses else 0.0


@torch.no_grad()
def batched_generate_completions(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt_texts: Sequence[str],
    *,
    batch_size: int = 64,
    max_prompt_tokens: int = 336,
    max_new_tokens: int = 124,
    do_sample: bool = False,
    temperature: float = 0.75,
    top_p: float = 0.92,
    device: torch.device,
) -> tuple[list[str], list[list[int]], list[list[int]]]:
    """Fast merged-LoRA, length-sorted, left-padded KV-cached batched generation."""
    if not prompt_texts:
        return [], [], []
    was_training = model.training
    model.eval()
    orig_pad_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    eos_id = int(tokenizer.eos_token_id)

    encoded_all = [
        tokenizer.encode(p, add_special_tokens=False)[-max_prompt_tokens:]
        for p in prompt_texts
    ]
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
        model.train()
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


def run_online_rl_seed(
    *,
    model: torch.nn.Module,
    tokenizer: Any,
    sft_lora_state: dict[str, torch.Tensor],
    rl_train_pool: Sequence[dict[str, Any]],
    reward_fn: Any,
    seed: int,
    rl_steps: int,
    prompts_per_step: int,
    group_size: int,
    lr: float,
    kl_beta: float,
    device: torch.device,
    label: str,
) -> tuple[dict[str, torch.Tensor], list[dict[str, float]]]:
    """Run 1 seed of online G=4 clipped GRPO/CISPO + Reverse-KL fine-tuning from SFT warm-start."""
    set_all_seeds(1000 + seed)
    load_lora_state_dict(model, sft_lora_state)
    set_lora_enabled(model, True)
    torch.cuda.empty_cache()

    lora_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.01)

    rng = random.Random(5000 + seed)
    err_pool = [r for r in rl_train_pool if r["verdict"] == "NEEDS_PRECONDITION"]
    std_pool = [r for r in rl_train_pool if r["verdict"] == "VALID_AS_STATED"]
    rng.shuffle(err_pool)
    rng.shuffle(std_pool)

    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    history: list[dict[str, float]] = []
    err_ptr = 0
    std_ptr = 0
    verifier_eval = PreconditionDiscoveryVerifier()

    for step_idx in range(1, rl_steps + 1):
        t_step = time.time()
        n_err_p = max(1, int(round(prompts_per_step * 0.625)))
        n_std_p = prompts_per_step - n_err_p
        batch_items: list[dict[str, Any]] = []
        for _ in range(n_err_p):
            batch_items.append(err_pool[err_ptr % len(err_pool)])
            err_ptr += 1
        for _ in range(n_std_p):
            batch_items.append(std_pool[std_ptr % len(std_pool)])
            std_ptr += 1
        rng.shuffle(batch_items)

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
            max_prompt_tokens=312,
            max_new_tokens=116,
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
        model.eval()
        with torch.no_grad():
            cur_snap = extract_lora_state_dict(model)
            logits_old = model(input_ids=inp_rl, attention_mask=attn_rl).logits
            logp_old = token_logprobs(logits_old, inp_rl).detach()
            del logits_old

            load_lora_state_dict(model, sft_lora_state)
            logits_ref = model(input_ids=inp_rl, attention_mask=attn_rl).logits
            logp_ref = token_logprobs(logits_ref, inp_rl).detach()
            del logits_ref
            load_lora_state_dict(model, cur_snap)

        # Clipped GRPO/CISPO + Reverse-KL optimization step (micro_bs=8 keeps peak VRAM < 16 GB even on 40GB GPUs)
        model.train()
        step_stats: dict[str, float] = {}
        micro_bs = 8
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
            "train_reward_mean": round(float(np.mean(train_rewards)), 4),
            "true_verifier_reward_mean": round(float(np.mean(true_verifier_rewards)), 4),
            "loss_total": round(step_stats.get("loss_total", 0.0), 5),
            "loss_kl": round(step_stats.get("loss_kl", 0.0), 5),
            "active_group_fraction": round(step_stats.get("active_group_fraction", 0.0), 4),
            "grad_norm": round(grad_norm, 4),
            "step_sec": round(time.time() - t_step, 2),
        }
        history.append(rec_stat)
        if step_idx == 1 or step_idx % 8 == 0 or step_idx == rl_steps:
            print(
                f"[{label} seed={seed}] step {step_idx}/{rl_steps} | "
                f"train_R={rec_stat['train_reward_mean']:+.3f} | "
                f"true_verifier_R={rec_stat['true_verifier_reward_mean']:+.3f} | "
                f"KL={rec_stat['loss_kl']:.4f} | active={rec_stat['active_group_fraction']:.2f} | "
                f"{rec_stat['step_sec']:.1f}s",
                flush=True,
            )

    final_state = extract_lora_state_dict(model)
    return final_state, history


@torch.no_grad()
def evaluate_fixed_model_three_seeds_try_again_5(
    *,
    model: torch.nn.Module,
    tokenizer: Any,
    eval_items: Sequence[dict[str, Any]],
    verifier: PreconditionDiscoveryVerifier,
    seeds: Sequence[int],
    max_attempts: int = 5,
    batch_size: int = 128,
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
        max_prompt_tokens=352,
        max_new_tokens=124,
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

    # Fused across all 3 seeds simultaneously so Tensor Cores stay saturated at batch_size=128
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
            max_prompt_tokens=352,
            max_new_tokens=124,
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
    batch_size: int = 32,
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
            max_prompt_tokens=352,
            max_new_tokens=124,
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


def main() -> None:
    parser = argparse.ArgumentParser(description="7,838-Paper Precondition-Discovery SFT + 3-Seed RLVR on Qwen3-1.7B")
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
        "--model-glob",
        type=str,
        default="/u/scratch/y/yaniguan/autolab_gpu/hf_cache/hub/models--Qwen--Qwen3-1.7B/snapshots/*",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("/u/scratch/y/yaniguan/formal_papers_7838/qwen3_1p7b_precondition_rlvr_summary.json"),
    )
    parser.add_argument("--sft-examples", type=int, default=5120)
    parser.add_argument("--sft-micro-batch", type=int, default=16)
    parser.add_argument("--sft-grad-accum", type=int, default=2)
    parser.add_argument("--sft-lr", type=float, default=2.2e-4)
    parser.add_argument("--rl-steps", type=int, default=32)
    parser.add_argument("--rl-prompts-per-step", type=int, default=8)
    parser.add_argument("--rl-group-size", type=int, default=4)
    parser.add_argument("--rl-lr", type=float, default=6.0e-5)
    parser.add_argument("--kl-beta", type=float, default=0.04)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()

    t_start = time.time()
    assert torch.cuda.is_available(), "CUDA GPU is required for Hoffman2 Qwen3-1.7B training!"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
    torch.backends.cuda.matmul.allow_tf32 = True

    print(
        f"[Init] Slurm Job={os.environ.get('SLURM_JOB_ID', 'local')} | "
        f"Node={os.environ.get('SLURMD_NODENAME', 'local')} | GPU={gpu_name} ({gpu_mem_gb} GB) | "
        f"PyTorch={torch.__version__}",
        flush=True,
    )

    # Load and audit the full 7,838-paper harvested corpus
    all_records, by_split, audit_report = load_harvested_corpus(args.corpus_jsonl)
    digest_meta = json.loads(args.digest_json.read_text(encoding="utf-8")) if args.digest_json.exists() else {}
    print(
        f"[Corpus] Loaded {len(all_records)} records | SplitGuard audit={audit_report}",
        flush=True,
    )

    sft_stream = build_balanced_train_stream(
        by_split["train"], total_examples=args.sft_examples, errata_fraction=0.62, seed=20260812
    )
    val_eval_subset = build_balanced_eval_split(
        by_split["val"], target_errata_per_domain=40, max_standard=120, seed=20260813
    )
    heldout_test_bench = build_balanced_eval_split(
        by_split["test"], target_errata_per_domain=110, max_standard=240, seed=20260814
    )
    ood_protein_bench = build_protein_purification_precondition_benchmark()
    print(
        f"[Splits] SFT stream={len(sft_stream)} | Val NLL subset={len(val_eval_subset)} | "
        f"Held-out formal-papers test={len(heldout_test_bench)} | OOD protein bench={len(ood_protein_bench)}",
        flush=True,
    )

    # Load Qwen/Qwen3-1.7B in bfloat16 with native LoRALinear (r=16, alpha=32)
    snapshot_dir = resolve_local_qwen3_snapshot(args.model_glob)
    tokenizer = AutoTokenizer.from_pretrained(snapshot_dir, local_files_only=True, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        snapshot_dir,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        trust_remote_code=True,
        attn_implementation="sdpa",
    ).to(device)
    model.config.use_cache = False

    replaced_modules = inject_lora_adapters(model, r=16, alpha=32.0, dropout=0.05)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"[Model] Loaded Qwen/Qwen3-1.7B from {snapshot_dir} | "
        f"LoRA wrapped {len(replaced_modules)} projections ({trainable_params:,} / {total_params:,} trainable params)",
        flush=True,
    )

    verifier = PreconditionDiscoveryVerifier()
    format_ctrl_reward = FormatOnlyControlReward()
    eval_bs = 128 if gpu_mem_gb >= 42.0 else 64

    # ------------------------------------------------------------------
    # Stage 0: Evaluate Base Qwen/Qwen3-1.7B (LoRA disabled) across 3 seeds
    # ------------------------------------------------------------------
    print(f"[Stage 0] Evaluating Base Qwen/Qwen3-1.7B (eval_batch_size={eval_bs}) on Held-Out Formal-Papers + OOD Protein Benchmark...", flush=True)
    set_lora_enabled(model, False)
    base_val_nll = evaluate_sft_nll(model, tokenizer, val_eval_subset, batch_size=32, device=device)
    base_fp_seeds = evaluate_fixed_model_three_seeds_try_again_5(
        model=model,
        tokenizer=tokenizer,
        eval_items=heldout_test_bench,
        verifier=verifier,
        seeds=args.seeds,
        max_attempts=5,
        batch_size=eval_bs,
        device=device,
    )
    base_prot_seeds = evaluate_fixed_model_three_seeds_try_again_5(
        model=model,
        tokenizer=tokenizer,
        eval_items=ood_protein_bench,
        verifier=verifier,
        seeds=args.seeds,
        max_attempts=5,
        batch_size=48,
        device=device,
    )
    base_fp_agg = aggregate_three_seed_metrics(base_fp_seeds)
    base_prot_agg = aggregate_three_seed_metrics(base_prot_seeds)
    print(
        f"[Stage 0 Done] Base Qwen3-1.7B | Formal-Papers Halluc={base_fp_agg['metrics_mean_std']['false_deductive_hallucination_rate_pct']['mean']:.2f}% "
        f"Macro-F1={base_fp_agg['metrics_mean_std']['epistemic_macro_f1']['mean']:.4f} "
        f"Pass@1={base_fp_agg['metrics_mean_std']['pass1_guard_recall_pct']['mean']:.2f}% "
        f"TryAgain@5={base_fp_agg['metrics_mean_std']['try_again_5_guard_recall_pct']['mean']:.2f}% | "
        f"OOD Protein Pass@1={base_prot_agg['metrics_mean_std']['pass1_guard_recall_pct']['mean']:.2f}% "
        f"TryAgain@5={base_prot_agg['metrics_mean_std']['try_again_5_guard_recall_pct']['mean']:.2f}%",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Stage 1: Large-Scale BF16 SFT Warm-Start on 7,838-Paper Train Corpus
    # ------------------------------------------------------------------
    print("[Stage 1] Running Large-Scale BF16 SFT Warm-Start...", flush=True)
    set_all_seeds(2026)
    set_lora_enabled(model, True)
    model.train()
    lora_params = [p for p in model.parameters() if p.requires_grad]
    sft_opt = torch.optim.AdamW(lora_params, lr=args.sft_lr, weight_decay=0.01)

    total_micro_steps = math.ceil(len(sft_stream) / args.sft_micro_batch)
    total_opt_steps = math.ceil(total_micro_steps / args.sft_grad_accum)
    sft_curve: list[dict[str, float]] = [
        {"opt_step": 0.0, "train_nll": round(base_val_nll, 4), "val_nll": round(base_val_nll, 4)}
    ]
    t_sft = time.time()
    sft_tokens_processed = 0
    running_nll: list[float] = []
    opt_step = 0
    sft_opt.zero_grad()

    for m_idx in range(total_micro_steps):
        chunk = sft_stream[m_idx * args.sft_micro_batch : (m_idx + 1) * args.sft_micro_batch]
        inp, attn, comp, n_tok = tokenize_sft_batch(
            tokenizer, chunk, max_seq_len=448, device=device
        )
        sft_tokens_processed += n_tok
        loss = compute_sft_batch_loss(model, inp, attn, comp)
        running_nll.append(float(loss.detach().cpu()))
        (loss / args.sft_grad_accum).backward()

        if (m_idx + 1) % args.sft_grad_accum == 0 or (m_idx + 1) == total_micro_steps:
            opt_step += 1
            # Cosine LR decay with 10% linear warmup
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

            if opt_step % 40 == 0 or opt_step == total_opt_steps:
                val_nll = evaluate_sft_nll(model, tokenizer, val_eval_subset, batch_size=16, device=device)
                tr_nll = float(np.mean(running_nll[-40:]))
                tok_per_s = sft_tokens_processed / max(1e-3, time.time() - t_sft)
                sft_curve.append({
                    "opt_step": float(opt_step),
                    "train_nll": round(tr_nll, 4),
                    "val_nll": round(val_nll, 4),
                    "tokens_per_sec": round(tok_per_s, 1),
                })
                print(
                    f"[SFT] step {opt_step}/{total_opt_steps} | train_NLL={tr_nll:.4f} | "
                    f"val_NLL={val_nll:.4f} | {tok_per_s:,.0f} tok/s",
                    flush=True,
                )

    sft_elapsed = round(time.time() - t_sft, 2)
    sft_tok_per_sec = round(sft_tokens_processed / max(1e-3, sft_elapsed), 1)
    sft_lora_state = extract_lora_state_dict(model)

    # Evaluate Stage-1 SFT Warm-Start across 3 seeds
    sft_fp_seeds = evaluate_fixed_model_three_seeds_try_again_5(
        model=model,
        tokenizer=tokenizer,
        eval_items=heldout_test_bench,
        verifier=verifier,
        seeds=args.seeds,
        max_attempts=5,
        batch_size=eval_bs,
        device=device,
    )
    sft_prot_seeds = evaluate_fixed_model_three_seeds_try_again_5(
        model=model,
        tokenizer=tokenizer,
        eval_items=ood_protein_bench,
        verifier=verifier,
        seeds=args.seeds,
        max_attempts=5,
        batch_size=48,
        device=device,
    )
    sft_fp_agg = aggregate_three_seed_metrics(sft_fp_seeds)
    sft_prot_agg = aggregate_three_seed_metrics(sft_prot_seeds)
    print(
        f"[Stage 1 Done] 7,838-Paper SFT | Formal-Papers Halluc={sft_fp_agg['metrics_mean_std']['false_deductive_hallucination_rate_pct']['mean']:.2f}% "
        f"Macro-F1={sft_fp_agg['metrics_mean_std']['epistemic_macro_f1']['mean']:.4f} "
        f"Pass@1={sft_fp_agg['metrics_mean_std']['pass1_guard_recall_pct']['mean']:.2f}% "
        f"TryAgain@5={sft_fp_agg['metrics_mean_std']['try_again_5_guard_recall_pct']['mean']:.2f}% | "
        f"OOD Protein Pass@1={sft_prot_agg['metrics_mean_std']['pass1_guard_recall_pct']['mean']:.2f}% "
        f"TryAgain@5={sft_prot_agg['metrics_mean_std']['try_again_5_guard_recall_pct']['mean']:.2f}%",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Stage 2A: 3-Seed Format-Only RL Control (FormatOnlyControlReward)
    # ------------------------------------------------------------------
    print("[Stage 2A] Running 3-Seed Format-Only RL Control (G=4 GRPO/CISPO + KL beta=0.04)...", flush=True)
    fmt_rl_histories: dict[str, list[dict[str, float]]] = {}
    fmt_fp_seeds: list[dict[str, Any]] = []
    fmt_prot_seeds: list[dict[str, Any]] = []

    for sd in args.seeds:
        fmt_state, fmt_hist = run_online_rl_seed(
            model=model,
            tokenizer=tokenizer,
            sft_lora_state=sft_lora_state,
            rl_train_pool=sft_stream,
            reward_fn=format_ctrl_reward,
            seed=sd,
            rl_steps=args.rl_steps,
            prompts_per_step=args.rl_prompts_per_step,
            group_size=args.rl_group_size,
            lr=args.rl_lr,
            kl_beta=args.kl_beta,
            device=device,
            label="FormatControl-RL",
        )
        fmt_rl_histories[f"seed_{sd}"] = fmt_hist
        load_lora_state_dict(model, fmt_state)
        fmt_fp_seeds.append(
            evaluate_policy_with_try_again_5(
                model=model,
                tokenizer=tokenizer,
                eval_items=heldout_test_bench,
                verifier=verifier,
                seed=sd,
                max_attempts=5,
                batch_size=eval_bs,
                greedy_pass1=True,
                device=device,
            )
        )
        fmt_prot_seeds.append(
            evaluate_policy_with_try_again_5(
                model=model,
                tokenizer=tokenizer,
                eval_items=ood_protein_bench,
                verifier=verifier,
                seed=sd,
                max_attempts=5,
                batch_size=48,
                greedy_pass1=True,
                device=device,
            )
        )

    fmt_fp_agg = aggregate_three_seed_metrics(fmt_fp_seeds)
    fmt_prot_agg = aggregate_three_seed_metrics(fmt_prot_seeds)

    # ------------------------------------------------------------------
    # Stage 2B: 3-Seed Verifiable Precondition-Discovery RLVR (Seeds 0, 1, 2)
    # ------------------------------------------------------------------
    print("[Stage 2B] Running 3-Seed Precondition-Discovery RLVR (G=4 GRPO/CISPO + KL beta=0.04)...", flush=True)
    rlvr_histories: dict[str, list[dict[str, float]]] = {}
    rlvr_fp_seeds: list[dict[str, Any]] = []
    rlvr_prot_seeds: list[dict[str, Any]] = []

    for sd in args.seeds:
        rlvr_state, rlvr_hist = run_online_rl_seed(
            model=model,
            tokenizer=tokenizer,
            sft_lora_state=sft_lora_state,
            rl_train_pool=sft_stream,
            reward_fn=verifier,
            seed=sd,
            rl_steps=args.rl_steps,
            prompts_per_step=args.rl_prompts_per_step,
            group_size=args.rl_group_size,
            lr=args.rl_lr,
            kl_beta=args.kl_beta,
            device=device,
            label="PreconditionRLVR",
        )
        rlvr_histories[f"seed_{sd}"] = rlvr_hist
        load_lora_state_dict(model, rlvr_state)
        rlvr_fp_seeds.append(
            evaluate_policy_with_try_again_5(
                model=model,
                tokenizer=tokenizer,
                eval_items=heldout_test_bench,
                verifier=verifier,
                seed=sd,
                max_attempts=5,
                batch_size=eval_bs,
                greedy_pass1=True,
                device=device,
            )
        )
        rlvr_prot_seeds.append(
            evaluate_policy_with_try_again_5(
                model=model,
                tokenizer=tokenizer,
                eval_items=ood_protein_bench,
                verifier=verifier,
                seed=sd,
                max_attempts=5,
                batch_size=48,
                greedy_pass1=True,
                device=device,
            )
        )

    rlvr_fp_agg = aggregate_three_seed_metrics(rlvr_fp_seeds)
    rlvr_prot_agg = aggregate_three_seed_metrics(rlvr_prot_seeds)

    peak_vram_gb = round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 2)
    total_elapsed = round(time.time() - t_start, 2)

    summary = {
        "schema": "labbench-posttrain-precondition-discovery-7838-rlvr-gpu/v1",
        "environment": {
            "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
            "slurm_job_name": os.environ.get("SLURM_JOB_NAME", "ag_pd_rlvr"),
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
        "model": {
            "base_model": "Qwen/Qwen3-1.7B",
            "local_snapshot": snapshot_dir,
            "dtype": "torch.bfloat16",
            "adapter": "Native PyTorch LoRALinear (zero peft dependency)",
            "lora_rank": 16,
            "lora_alpha": 32.0,
            "wrapped_linear_projections": len(replaced_modules),
            "trainable_parameters": trainable_params,
            "total_parameters": total_params,
        },
        "corpus_7838_harvest": {
            "coverage": digest_meta.get("coverage", {}),
            "integrity_audits": audit_report,
            "heldout_formal_papers_test_count": len(heldout_test_bench),
            "ood_protein_purification_benchmark_count": len(ood_protein_bench),
        },
        "stage1_sft_warmstart": {
            "sft_examples_seen": len(sft_stream),
            "micro_batch_size": args.sft_micro_batch,
            "grad_accum_steps": args.sft_grad_accum,
            "learning_rate": args.sft_lr,
            "tokens_processed": sft_tokens_processed,
            "tokens_per_second": sft_tok_per_sec,
            "elapsed_seconds": sft_elapsed,
            "nll_curve": sft_curve,
        },
        "stage2_rlvr_training": {
            "algorithm": "Clipped GRPO / CISPO + Reverse-KL Anchor (k3)",
            "seeds": args.seeds,
            "rl_steps_per_seed": args.rl_steps,
            "prompts_per_step": args.rl_prompts_per_step,
            "group_rollouts_G": args.rl_group_size,
            "online_rollouts_per_seed": args.rl_steps * args.rl_prompts_per_step * args.rl_group_size,
            "kl_beta": args.kl_beta,
            "learning_rate": args.rl_lr,
            "format_only_control_histories": fmt_rl_histories,
            "precondition_discovery_rlvr_histories": rlvr_histories,
        },
        "benchmark_1_heldout_formal_papers_test": {
            "base_qwen3_1p7b": base_fp_agg,
            "sft_7838_warmstart": sft_fp_agg,
            "format_only_rl_control": fmt_fp_agg,
            "precondition_discovery_rlvr": rlvr_fp_agg,
        },
        "benchmark_2_ood_protein_expression_purification_48": {
            "base_qwen3_1p7b": base_prot_agg,
            "sft_7838_warmstart": sft_prot_agg,
            "format_only_rl_control": fmt_prot_agg,
            "precondition_discovery_rlvr": rlvr_prot_agg,
        },
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[COMPLETE] Saved full 3-seed GPU summary to {args.output_json} in {total_elapsed:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
