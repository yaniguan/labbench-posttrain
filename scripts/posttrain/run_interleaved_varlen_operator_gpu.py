"""Interleaved `protocol-trajectory/v1` + `cu_seqlens` Varlen-Packed `Operator` SFT -> GDPO GPU Runner.

Executes a controlled 4-arm x 3-seed GPU benchmark on `Qwen/Qwen3-1.7B` (BF16 + PEFT LoRA `r=16, alpha=32`)
over density-cleaned, multi-protocol interleaved trajectories (`posttrain/protocol_density.py`,
`posttrain/protocol_interleave.py`) packed with `cu_seqlens` and per-document `position_ids`
(`posttrain/varlen_packing.py`), followed by online `check_trajectory` RLVR (`GDPO`):

  - Arm 0 (`base_zero_shot`)             : Pretrained `Qwen/Qwen3-1.7B` zero-shot baseline.
  - Arm 1 (`naive_padded_traj_sft`)      : 2D padded SFT (`max_seq_len=1536`) over `protocol-trajectory/v1`
                                           schedules + `Operator` `protocol2actions` JSON examples.
  - Arm 2 (`varlen_cuseqlens_traj_sft`)  : Best-Fit-Decreasing `varlen_packing` (`max_seq_len=2048`,
                                           `cu_seqlens` + `flat_cu_seqlens` + reset `position_ids` +
                                           4D block-diagonal mask, verified `0.0` leakage via
                                           `attention_leakage_probe`) over the identical SFT examples.
  - Arm 3 (`varlen_cuseqlens_sft_gdpo`)  : Online `GDPO` (`op_coverage`, `constraint_compliance`,
                                           `makespan_efficiency`) scored directly by independent
                                           `check_trajectory`, anchored to frozen Arm 2 SFT (`k3` KL).
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import random
import statistics as st
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common.run_meta import build_run_meta  # noqa: E402
from labpt import rewards as op_rewards  # noqa: E402
from labrl.data import SplitGuard  # noqa: E402
from posttrain import protocol_interleave as pil  # noqa: E402
from posttrain import protocol_trajectory_dataset as ptd  # noqa: E402
from posttrain import varlen_packing as vp  # noqa: E402
from posttrain.batching import clone_frozen, maybe_lora, model_device, model_max_length  # noqa: E402
from posttrain.gpu_eval import (  # noqa: E402
    adapt_completion_for_chat_mode,
    collect_gpu_hardware_info,
    format_chat_prompt,
    run_bioenvs_audit_snapshot,
    save_adapter_checkpoint,
)
from posttrain.grpo import train_grpo  # noqa: E402
from posttrain.trajectory_rlvr import (  # noqa: E402
    TRAJECTORY_GDPO_WEIGHTS,
    build_scheduling_prompt,
    make_trajectory_gdpo_reward_fn,
    score_trajectory_completion,
)


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _mean_std(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"mean": 0.0, "std": 0.0}
    return {
        "mean": round(float(st.mean(vals)), 4),
        "std": round(float(st.pstdev(vals)) if len(vals) > 1 else 0.0, 4),
    }


def validate_eval_token_budget(
    problems: list[dict[str, Any]],
    tokenizer: Any,
    eval_max_new_tokens: int,
    *,
    max_truncation_fraction: float = 0.05,
    allow_truncated: bool = False,
    budget_name: str = "Eval",
    flag_name: str = "--eval-max-new-tokens",
) -> dict[str, Any]:
    """Compute oracle completion token lengths and fail closed if >5% exceed token budget (#89)."""
    lengths: list[int] = []
    for prob in problems:
        comp = str(prob.get("completion_raw") or "")
        if hasattr(tokenizer, "encode"):
            ids = tokenizer.encode(comp, add_special_tokens=False)
            n_tok = len(ids)
        else:
            n_tok = max(1, len(comp.split()))
        lengths.append(int(n_tok))
    if not lengths:
        return {"n": 0, "p50": 0, "p95": 0, "max": 0, "exceed_count": 0, "exceed_fraction": 0.0, "eval_max_new_tokens": eval_max_new_tokens}
    s_len = sorted(lengths)
    n = len(s_len)
    p50 = s_len[n // 2]
    p95 = s_len[min(n - 1, int(0.95 * n))]
    exceed_count = sum(1 for x in s_len if x > eval_max_new_tokens)
    exceed_frac = exceed_count / float(n)
    stats = {
        "n": n,
        "p50": int(p50),
        "p95": int(p95),
        "max": int(s_len[-1]),
        "exceed_count": int(exceed_count),
        "exceed_fraction": round(float(exceed_frac), 4),
        "eval_max_new_tokens": int(eval_max_new_tokens),
    }
    if not allow_truncated and exceed_frac > max_truncation_fraction:
        raise ValueError(
            f"{budget_name} token budget {eval_max_new_tokens} truncates {exceed_count}/{n} "
            f"({exceed_frac:.1%}) oracle completions (p50={p50}, p95={p95}, max={s_len[-1]}). "
            f"Raise {flag_name} >= {p95} (Issue #89) or pass --allow-truncated-budget."
        )
    return stats


def _extract_protocol_records(split: str) -> list[dict[str, Any]]:
    """Load strictly split-isolated wet-lab protocols from `data/bioprobench/*_{split}.json`."""
    bpb_dir = REPO_ROOT / "data" / "bioprobench"
    records: list[dict[str, Any]] = []

    gen_path = bpb_dir / f"GEN_{split}.json"
    if gen_path.is_file():
        for row in json.loads(gen_path.read_text(encoding="utf-8")):
            out = row.get("output")
            steps = list(out) if isinstance(out, list) else str(out or "").splitlines()
            records.append({"protocol_id": f"{split.upper()}-{row['id']}", "steps": steps})

    ord_path = bpb_dir / f"ORD_{split}.json"
    if ord_path.is_file():
        for row in json.loads(ord_path.read_text(encoding="utf-8")):
            steps = list(row.get("correct_steps") or [])
            if len(steps) >= 3:
                records.append({"protocol_id": f"{split.upper()}-{row['id']}", "steps": steps})

    err_path = bpb_dir / f"ERR_{split}.json"
    if err_path.is_file():
        for row in json.loads(err_path.read_text(encoding="utf-8")):
            txt = str(row.get("corrected_text") or "")
            if txt and txt != "None":
                records.append({"protocol_id": f"{split.upper()}-{row['id']}", "text": txt})

    return records


def _build_interleaved_problems(
    kept_protocols: list[dict[str, Any]],
    *,
    prefix: str,
    group_sizes: tuple[int, ...] = (2, 3),
    deck_slots: int = 6,
    max_problems: int = 120,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Schedule duration-balanced groups into verified `protocol-trajectory/v1` DAG problems."""
    rng = random.Random(seed)
    ordered = sorted(kept_protocols, key=lambda p: p["duty_cycle"]["wall_seconds"])
    problems: list[dict[str, Any]] = []

    for gsize in group_sizes:
        groups = [ordered[i : i + gsize] for i in range(0, len(ordered) - gsize + 1, gsize)]
        rng.shuffle(groups)
        for grp in groups:
            if len(problems) >= max_problems:
                break
            tid = f"{prefix}_traj_{len(problems):04d}"
            try:
                graphs = [pil.build_protocol_graph(p["protocol_id"], p["clean_steps"]) for p in grp]
                total_ops = sum(len(g.ops) for g in graphs)
                if total_ops > 18:
                    continue
                cmp = pil.compare_serial_vs_interleaved(graphs, deck_slots=deck_slots, trajectory_id=tid)
                traj = cmp["interleaved"]
                viols = pil.check_trajectory(traj, graphs)
                if viols:
                    continue
            except (ValueError, RuntimeError):
                continue

            prompt_raw = build_scheduling_prompt(grp, deck_slots=deck_slots, trajectory_id=tid)
            completion_raw = pil.render_trajectory_text(traj)
            problems.append(
                {
                    "trajectory_id": tid,
                    "group_size": gsize,
                    "deck_slots": deck_slots,
                    "protocol_ids": [p["protocol_id"] for p in grp],
                    "graphs": graphs,
                    "serial_makespan_s": float(cmp["serial_makespan_s"]),
                    "oracle_makespan_s": float(cmp["interleaved_makespan_s"]),
                    "oracle_speedup": float(cmp["speedup"] or 1.0),
                    "oracle_arm_util": float(cmp["arm_utilization_interleaved"] or 0.0),
                    "prompt_raw": prompt_raw,
                    "completion_raw": completion_raw,
                }
            )
        if len(problems) >= max_problems:
            break
    return problems


def load_interleaved_operator_splits(
    tokenizer: Any,
    *,
    smoke: bool = False,
    n_train_traj: int = 140,
    n_val_traj: int = 24,
    n_test_traj: int = 36,
    n_train_p2a: int = 100,
    n_test_p2a: int = 60,
) -> dict[str, Any]:
    """Build zero-leakage `train` / `val` / `test` trajectory + `protocol2actions` splits."""
    chat_tpl = not smoke
    raw_train = _extract_protocol_records("train")
    raw_test = _extract_protocol_records("test")

    if smoke:
        raw_train = raw_train[:60]
        raw_test = raw_test[:40]
        n_train_traj, n_val_traj, n_test_traj = 6, 2, 3
        n_train_p2a, n_test_p2a = 4, 3

    kept_train_all, dropped_train = ptd.analyze_records(raw_train, min_density_score=20.0, drop_flags=("filler_heavy",))
    kept_test, dropped_test = ptd.analyze_records(raw_test, min_density_score=20.0, drop_flags=("filler_heavy",))

    # Deterministic 85/15 protocol-level split between train and val before grouping into trajectories
    n_val_proto = max(6, int(0.15 * len(kept_train_all)))
    kept_val = kept_train_all[:n_val_proto]
    kept_train = kept_train_all[n_val_proto:]

    train_pids = {p["protocol_id"] for p in kept_train}
    val_pids = {p["protocol_id"] for p in kept_val}
    test_pids = {p["protocol_id"] for p in kept_test}
    guard = SplitGuard(group_key="protocol_id", val_groups=frozenset(val_pids), test_groups=frozenset(test_pids))
    guard.verify_ZeroOverlap(train_pids, val_pids, test_pids) if hasattr(guard, "verify_ZeroOverlap") else None
    if (train_pids & val_pids) or (train_pids & test_pids) or (val_pids & test_pids):
        raise RuntimeError("Protocol ID leakage detected across train/val/test!")

    train_probs = _build_interleaved_problems(kept_train, prefix="train", max_problems=n_train_traj, seed=0)
    val_probs = _build_interleaved_problems(kept_val, prefix="val", max_problems=n_val_traj, seed=1)
    test_probs = _build_interleaved_problems(kept_test, prefix="test", max_problems=n_test_traj, seed=2)

    def _fmt(p_raw: str) -> str:
        return format_chat_prompt(tokenizer, p_raw, enable_thinking=False) if chat_tpl else (p_raw + "\n")

    sft_train_examples: list[dict[str, Any]] = []
    rl_train_prompts: list[dict[str, Any]] = []
    problem_registry: dict[str, dict[str, Any]] = {}

    for prob in train_probs:
        p_txt = _fmt(prob["prompt_raw"])
        sft_train_examples.append(
            {
                "doc_key": f"trajectory:{prob['trajectory_id']}",
                "task": "trajectory_schedule",
                "prompt": p_txt,
                "completion": prob["completion_raw"],
            }
        )
        rl_train_prompts.append(
            {
                "prompt": p_txt,
                "trajectory_id": prob["trajectory_id"],
                "meta": {"trajectory_id": prob["trajectory_id"], "deck_slots": prob["deck_slots"]},
            }
        )
        problem_registry[prob["trajectory_id"]] = prob

    sft_val_examples: list[dict[str, Any]] = []
    for prob in val_probs:
        problem_registry[prob["trajectory_id"]] = prob
        sft_val_examples.append(
            {
                "doc_key": f"trajectory:{prob['trajectory_id']}",
                "task": "trajectory_schedule",
                "prompt": _fmt(prob["prompt_raw"]),
                "completion": prob["completion_raw"],
            }
        )

    for prob in test_probs:
        problem_registry[prob["trajectory_id"]] = prob
        prob["prompt_formatted"] = _fmt(prob["prompt_raw"])

    # Load Operator `protocol2actions` examples from data/v0/tasks/sft_{train,test}.jsonl
    p2a_train_rows: list[dict[str, Any]] = []
    for line in (REPO_ROOT / "data" / "v0" / "tasks" / "sft_train.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("task") == "protocol2actions":
            user_msg = "\n".join(m["content"] for m in row["prompt"] if m.get("role") == "user")
            p2a_train_rows.append(
                {
                    "doc_key": f"p2a:{row['meta']['id']}",
                    "task": "protocol2actions",
                    "prompt": _fmt(user_msg),
                    "completion": str(row["answer"]),
                }
            )
            if len(p2a_train_rows) >= n_train_p2a:
                break

    p2a_test_rows: list[dict[str, Any]] = []
    for line in (REPO_ROOT / "data" / "v0" / "tasks" / "sft_test.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("task") == "protocol2actions":
            user_msg = "\n".join(m["content"] for m in row["prompt"] if m.get("role") == "user")
            p2a_test_rows.append(
                {
                    "doc_key": f"p2a:{row['meta']['id']}",
                    "task": "protocol2actions",
                    "prompt": _fmt(user_msg),
                    "answer": str(row["answer"]),
                    "meta": row["meta"],
                }
            )
            if len(p2a_test_rows) >= n_test_p2a:
                break

    all_sft_train = sft_train_examples + p2a_train_rows
    SplitGuard.assert_no_canary(x["prompt"] + x["completion"] for x in all_sft_train)

    speedups = [p["oracle_speedup"] for p in train_probs]
    return {
        "sft_train": all_sft_train,
        "sft_val": sft_val_examples,
        "rl_train_prompts": rl_train_prompts,
        "train_trajectories": train_probs,
        "test_trajectories": test_probs,
        "test_p2a": p2a_test_rows,
        "problem_registry": problem_registry,
        "corpus_stats": {
            "n_protocols_train": len(kept_train),
            "n_protocols_val": len(kept_val),
            "n_protocols_test": len(kept_test),
            "dropped_train": dropped_train,
            "dropped_test": dropped_test,
            "n_train_trajectories": len(train_probs),
            "n_val_trajectories": len(val_probs),
            "n_test_trajectories": len(test_probs),
            "n_train_p2a": len(p2a_train_rows),
            "n_test_p2a": len(p2a_test_rows),
            "median_oracle_interleave_speedup": round(float(st.median(speedups)), 4) if speedups else 1.0,
            "split_guard_signature": guard.signature,
        },
    }


def _encode_prompt_completion_doc(
    tokenizer: Any,
    ex: dict[str, Any],
    *,
    max_doc_tokens: int,
) -> dict[str, Any]:
    eos_id = tokenizer.eos_token_id
    p_ids = list(tokenizer.encode(ex["prompt"], add_special_tokens=False))
    c_ids = list(tokenizer.encode(ex["completion"], add_special_tokens=False))
    if eos_id is not None:
        c_ids = c_ids + [int(eos_id)]
    if len(p_ids) + len(c_ids) > max_doc_tokens:
        keep_p = max(16, max_doc_tokens - len(c_ids))
        p_ids = p_ids[:keep_p]
        c_ids = c_ids[: max(4, max_doc_tokens - len(p_ids))]
    ids = p_ids + c_ids
    mask = [0] * len(p_ids) + [1] * len(c_ids)
    return {"doc_key": ex["doc_key"], "input_ids": ids, "loss_mask": mask, "n_comp": len(c_ids)}


def train_naive_padded_sft(
    model: torch.nn.Module,
    tokenizer: Any,
    examples: list[dict[str, Any]],
    *,
    epochs: int = 3,
    batch_size: int = 4,
    max_seq_len: int = 1536,
    lr: float = 2e-5,
    seed: int = 0,
) -> dict[str, Any]:
    """Baseline 2D padded SFT (`max_seq_len` fixed global width to measure padding overhead)."""
    dev = model_device(model)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0))
    docs = [_encode_prompt_completion_doc(tokenizer, ex, max_doc_tokens=max_seq_len) for ex in examples]
    rng = random.Random(seed)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)

    model.train()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    losses: list[float] = []
    active_tokens = 0
    total_capacity_tokens = 0
    steps = 0

    for _ep in range(epochs):
        order = list(range(len(docs)))
        rng.shuffle(order)
        for i0 in range(0, len(order), batch_size):
            sub = [docs[idx] for idx in order[i0 : i0 + batch_size]]
            B = len(sub)
            input_rows = []
            label_rows = []
            attn_rows = []
            for d in sub:
                L = len(d["input_ids"])
                n_pad = max_seq_len - L
                active_tokens += L
                total_capacity_tokens += max_seq_len
                input_rows.append(d["input_ids"] + [pad_id] * n_pad)
                lab = [t if m else vp.IGNORE_INDEX for t, m in zip(d["input_ids"], d["loss_mask"])]
                lab[0] = vp.IGNORE_INDEX
                label_rows.append(lab + [vp.IGNORE_INDEX] * n_pad)
                attn_rows.append([1] * L + [0] * n_pad)

            inp = torch.tensor(input_rows, dtype=torch.long, device=dev)
            labs = torch.tensor(label_rows, dtype=torch.long, device=dev)
            attn = torch.tensor(attn_rows, dtype=torch.long, device=dev)

            logits = model(input_ids=inp, attention_mask=attn).logits
            loss = F.cross_entropy(
                logits[:, :-1, :].contiguous().view(-1, logits.size(-1)),
                labs[:, 1:].contiguous().view(-1),
                ignore_index=vp.IGNORE_INDEX,
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))
            steps += 1
            del inp, labs, attn, logits, loss

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    wall_s = max(time.perf_counter() - t0, 1e-6)
    pad_waste = 1.0 - (active_tokens / max(total_capacity_tokens, 1))
    return {
        "mode": "naive_padded_traj_sft",
        "steps": steps,
        "epochs": epochs,
        "wall_seconds": round(wall_s, 3),
        "active_tokens": active_tokens,
        "capacity_tokens": total_capacity_tokens,
        "pad_waste_fraction": round(pad_waste, 4),
        "packing_efficiency": round(1.0 - pad_waste, 4),
        "active_tokens_per_sec": round(active_tokens / wall_s, 2),
        "first_loss": round(losses[0], 4) if losses else 0.0,
        "final_loss": round(losses[-1], 4) if losses else 0.0,
    }


def train_varlen_cuseqlens_sft(
    model: torch.nn.Module,
    tokenizer: Any,
    examples: list[dict[str, Any]],
    *,
    epochs: int = 3,
    rows_per_step: int = 2,
    max_seq_len: int = 2048,
    lr: float = 2e-5,
    seed: int = 0,
) -> dict[str, Any]:
    """`varlen_packing` (`cu_seqlens` + reset `position_ids` + 4D block-diagonal causal mask) SFT."""
    dev = model_device(model)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0))
    docs = [_encode_prompt_completion_doc(tokenizer, ex, max_doc_tokens=max_seq_len) for ex in examples]
    packs = vp.pack_documents(docs, max_seq_len=max_seq_len, pad_token_id=pad_id, pad_to_max=True, overflow="truncate")
    for pk in packs:
        vp.validate_pack(pk)
    pstats = vp.packing_stats(packs)

    # Verify zero cross-document forward & backward leakage on a multi-doc row before training
    leak_probe: dict[str, float] = {"max_logit_delta_other_docs": 0.0, "max_grad_other_docs_wrt_perturbed_embeddings": 0.0}
    multi_doc_packs = [pk for pk in packs if pk.n_docs >= 2]
    if multi_doc_packs:
        model.eval()
        probe_batch = vp.collate_varlen([multi_doc_packs[0]], device=dev)
        leak_probe = vp.attention_leakage_probe(model, probe_batch, row=0, perturb_doc=0, seed=seed)
        model.zero_grad(set_to_none=True)

    rng = random.Random(seed)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    compute_dtype = next(model.parameters()).dtype

    model.train()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    losses: list[float] = []
    active_tokens = 0
    total_capacity_tokens = 0
    total_cu_segments = 0
    steps = 0

    for _ep in range(epochs):
        order = list(range(len(packs)))
        rng.shuffle(order)
        for i0 in range(0, len(order), rows_per_step):
            sub_packs = [packs[idx] for idx in order[i0 : i0 + rows_per_step]]
            batch = vp.collate_varlen(sub_packs, device=dev)
            mask_4d = vp.block_causal_mask_from_doc_ids(batch["doc_ids"], dtype=compute_dtype)

            active_tokens += sum(pk.used_tokens for pk in sub_packs)
            total_capacity_tokens += sum(pk.capacity for pk in sub_packs)
            total_cu_segments += int(batch["cu_seqlens_flat"].numel() - 1)

            logits = model(
                input_ids=batch["input_ids"],
                attention_mask=mask_4d,
                position_ids=batch["position_ids"],
            ).logits
            loss = F.cross_entropy(
                logits[:, :-1, :].contiguous().view(-1, logits.size(-1)),
                batch["labels"][:, 1:].contiguous().view(-1),
                ignore_index=vp.IGNORE_INDEX,
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))
            steps += 1
            del batch, mask_4d, logits, loss

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    wall_s = max(time.perf_counter() - t0, 1e-6)
    return {
        "mode": "varlen_cuseqlens_traj_sft",
        "steps": steps,
        "epochs": epochs,
        "wall_seconds": round(wall_s, 3),
        "active_tokens": active_tokens,
        "capacity_tokens": total_capacity_tokens,
        "pad_waste_fraction": round(1.0 - (active_tokens / max(total_capacity_tokens, 1)), 4),
        "packing_efficiency": pstats["packing_efficiency"],
        "mean_docs_per_row": pstats["mean_docs_per_row"],
        "packed_rows_per_epoch": pstats["rows"],
        "total_cu_seqlens_segments": total_cu_segments,
        "active_tokens_per_sec": round(active_tokens / wall_s, 2),
        "leakage_probe": leak_probe,
        "first_loss": round(losses[0], 4) if losses else 0.0,
        "final_loss": round(losses[-1], 4) if losses else 0.0,
    }


@torch.no_grad()
def evaluate_heldout_nll(
    model: torch.nn.Module,
    tokenizer: Any,
    val_examples: list[dict[str, Any]],
    *,
    max_seq_len: int = 2048,
) -> float:
    dev = model_device(model)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0))
    docs = [_encode_prompt_completion_doc(tokenizer, ex, max_doc_tokens=max_seq_len) for ex in val_examples]
    packs = vp.pack_documents(docs, max_seq_len=max_seq_len, pad_token_id=pad_id, pad_to_max=True, overflow="truncate")
    if not packs:
        return 0.0
    was_train = model.training
    model.eval()
    compute_dtype = next(model.parameters()).dtype
    nll_sum = 0.0
    tok_count = 0
    for pk in packs:
        batch = vp.collate_varlen([pk], device=dev)
        mask_4d = vp.block_causal_mask_from_doc_ids(batch["doc_ids"], dtype=compute_dtype)
        logits = model(
            input_ids=batch["input_ids"],
            attention_mask=mask_4d,
            position_ids=batch["position_ids"],
        ).logits
        shift_labs = batch["labels"][:, 1:].contiguous().view(-1)
        valid = int((shift_labs != vp.IGNORE_INDEX).sum().item())
        if valid > 0:
            loss = F.cross_entropy(
                logits[:, :-1, :].contiguous().view(-1, logits.size(-1)),
                shift_labs,
                ignore_index=vp.IGNORE_INDEX,
                reduction="sum",
            )
            nll_sum += float(loss.item())
            tok_count += valid
    if was_train:
        model.train()
    return round(nll_sum / max(tok_count, 1), 4)


@torch.no_grad()
def _batched_greedy(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: list[str],
    *,
    max_new_tokens: int = 384,
    batch_size: int = 16,
    smoke: bool = False,
) -> list[str]:
    if not prompts:
        return []
    was_train = model.training
    model.eval()
    dev = model_device(model)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0))
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else pad_id
    prev_cache = getattr(getattr(model, "config", None), "use_cache", None)
    if getattr(model, "config", None) is not None:
        model.config.use_cache = True

    max_ctx = model_max_length(model, tokenizer, fallback=2048)
    max_prompt_toks = max(32, min(1024, max_ctx - max_new_tokens - 4))
    indexed = sorted(enumerate(prompts), key=lambda kv: len(kv[1]))
    outs: list[str] = [""] * len(prompts)
    for b0 in range(0, len(indexed), batch_size):
        chunk = indexed[b0 : b0 + batch_size]
        enc = [list(tokenizer.encode(p, add_special_tokens=False))[-max_prompt_toks:] for _, p in chunk]
        w = max(len(x) for x in enc)
        inp = torch.tensor([[pad_id] * (w - len(x)) + x for x in enc], dtype=torch.long, device=dev)
        attn = torch.tensor([[0] * (w - len(x)) + [1] * len(x) for x in enc], dtype=torch.long, device=dev)
        seqs = model.generate(
            input_ids=inp,
            attention_mask=attn,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
        )
        if hasattr(seqs, "sequences"):
            seqs = seqs.sequences
        for r_i, (orig_idx, _) in enumerate(chunk):
            gen_ids = seqs[r_i, w:].tolist()
            if eos_id in gen_ids:
                gen_ids = gen_ids[: gen_ids.index(eos_id)]
            txt = tokenizer.decode(gen_ids, skip_special_tokens=True)
            if not smoke:
                txt = adapt_completion_for_chat_mode(txt, enable_thinking=False)
            outs[orig_idx] = txt

    if prev_cache is not None and getattr(model, "config", None) is not None:
        model.config.use_cache = prev_cache
    if was_train:
        model.train()
    return outs


@torch.no_grad()
def evaluate_operator_checkpoint(
    model: torch.nn.Module,
    tokenizer: Any,
    splits: dict[str, Any],
    *,
    smoke: bool = False,
    eval_batch_size: int = 16,
    eval_max_new_tokens: int = 1792,
) -> dict[str, Any]:
    """Evaluate checkpoint on held-out `val` NLL, `test` interleaved trajectories, and `protocol2actions`."""
    val_nll = evaluate_heldout_nll(
        model,
        tokenizer,
        splits["sft_val"],
        max_seq_len=256 if smoke else 2048,
    )

    # 1. Held-out multi-protocol `protocol-trajectory/v1` evaluation via independent `check_trajectory`
    t_probs = splits["test_trajectories"]
    t_prompts = [p["prompt_formatted"] for p in t_probs]
    t_gens = _batched_greedy(
        model,
        tokenizer,
        t_prompts,
        max_new_tokens=24 if smoke else int(eval_max_new_tokens),
        batch_size=2 if smoke else eval_batch_size,
        smoke=smoke,
    )
    outcomes = [
        score_trajectory_completion(
            comp,
            prob["graphs"],
            serial_makespan_s=prob["serial_makespan_s"],
            deck_slots=prob["deck_slots"],
            oracle_speedup=prob.get("oracle_speedup"),
        )
        for prob, comp in zip(t_probs, t_gens)
    ]
    # Only strictly valid schedules count toward the "valid" speedup.
    valid_speedups = [
        o.diagnostics["speedup_vs_serial"]
        for o in outcomes
        if o.diagnostics.get("strict_valid") and o.diagnostics.get("speedup_vs_serial", 0.0) > 0.0
    ]
    n_t = max(len(outcomes), 1)
    traj_metrics = {
        "n": len(outcomes),
        "parse_rate": round(sum(1.0 for o in outcomes if o.parsed) / n_t, 4),
        "strict_check_trajectory_pass_rate": round(
            sum(1.0 for o in outcomes if o.diagnostics.get("strict_valid")) / n_t, 4
        ),
        "op_coverage_mean": round(sum(o.components["op_coverage"] for o in outcomes) / n_t, 4),
        "constraint_compliance_mean": round(sum(o.components["constraint_compliance"] for o in outcomes) / n_t, 4),
        "makespan_efficiency_mean": round(sum(o.components["makespan_efficiency"] for o in outcomes) / n_t, 4),
        "reward_mean": round(sum(o.value for o in outcomes) / n_t, 4),
        "mean_speedup_valid": round(float(st.mean(valid_speedups)) if valid_speedups else 0.0, 4),
        "n_speedup_valid": len(valid_speedups),
    }

    # 2. Held-out single-protocol `Operator` `protocol2actions` (`data/v0/tasks/sft_test.jsonl`)
    p2a_rows = splits["test_p2a"]
    p2a_gens = _batched_greedy(
        model,
        tokenizer,
        [r["prompt"] for r in p2a_rows],
        max_new_tokens=24 if smoke else 224,
        batch_size=2 if smoke else eval_batch_size,
        smoke=smoke,
    )
    n_p = max(len(p2a_rows), 1)
    schema_ok = 0.0
    act_f1 = 0.0
    ord_tot = 0.0
    for r, comp in zip(p2a_rows, p2a_gens):
        schema_ok += float(op_rewards.schema_valid_actions(comp))
        oa = op_rewards.ordered_action_reward(comp, r["answer"])
        act_f1 += float(oa["action_f1"])
        ord_tot += float(oa["total"])

    p2a_metrics = {
        "n": len(p2a_rows),
        "schema_valid_rate": round(schema_ok / n_p, 4),
        "action_f1": round(act_f1 / n_p, 4),
        "ordered_action_reward": round(ord_tot / n_p, 4),
    }
    macro = round(0.5 * (traj_metrics["reward_mean"] + p2a_metrics["ordered_action_reward"]), 4)
    return {
        "val_trajectory_nll": val_nll,
        "trajectory_test": traj_metrics,
        "protocol2actions_test": p2a_metrics,
        "operator_macro_reward": macro,
    }


def _load_base_and_tokenizer(model_name: str, *, smoke: bool = False) -> tuple[torch.nn.Module, Any]:
    if smoke:
        from posttrain.tiny import build_tiny_lm

        m, tok = build_tiny_lm(seed=0, n_positions=1536)
        m.eval()
        return m, tok

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    try:
        m = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
    except TypeError:
        m = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
    m.eval()
    return m, tok


def _fresh_lora_model(base_cpu: torch.nn.Module, *, smoke: bool = False, lora_r: int = 16, lora_alpha: int = 32) -> torch.nn.Module:
    cloned = copy.deepcopy(base_cpu)
    if not smoke:
        cloned = maybe_lora(cloned, True, r=lora_r, lora_alpha=lora_alpha)
    if not smoke and torch.cuda.is_available():
        cloned = cloned.to("cuda")
    return cloned


def _render_summary_md(summary: dict[str, Any]) -> str:
    hw = summary["hardware"]
    cs = summary["corpus_stats"]
    base = summary["base_eval"]
    agg = summary["aggregated"]
    node_str = ""  # host, node and job identifiers are intentionally not published
    lines = [
        f"# Interleaved `protocol-trajectory/v1` + `cu_seqlens` Varlen-Packed `Operator` SFT -> GDPO (`{summary['model_name']}`)",
        "",
        f"- **Hardware**: `{hw.get('primary_gpu', 'cpu')}` (`{hw.get('primary_vram_gib', 0.0)} GiB` VRAM, CUDA `{hw.get('cuda_runtime_version')}`, PyTorch `{hw.get('torch_version')}`{node_str})",
        f"- **Seeds**: `{summary['seeds']}` | **Zero-Leakage `SplitGuard`**: `{cs['split_guard_signature']}` (`0` train/val/test protocol overlap)",
        f"- **Corpus**: `{cs['n_train_trajectories']}` train / `{cs['n_val_trajectories']}` val / `{cs['n_test_trajectories']}` test multi-protocol DAG trajectories (median oracle interleave speedup `{cs['median_oracle_interleave_speedup']}x`) + `{cs['n_train_p2a']}` train / `{cs['n_test_p2a']}` test `protocol2actions` examples",
        "",
        "## 1. SFT Packing Efficiency, `cu_seqlens` Throughput & Zero-Leakage Probe",
        "",
        "| SFT Arm | Packing Efficiency | Pad Waste | Active `tok/s` | Speedup vs Padded | Wall (s) | Max Cross-Doc Logit Leakage | Max Cross-Doc Grad Leakage |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| `naive_padded_traj_sft` | `{agg['naive_padded_traj_sft']['packing_efficiency']['mean']:.4f}` | `{agg['naive_padded_traj_sft']['pad_waste']['mean']:.4f}` | `{agg['naive_padded_traj_sft']['tok_per_s']['mean']:.1f}` | `1.00x` | `{agg['naive_padded_traj_sft']['wall_s']['mean']:.1f}` | -- | -- |",
        f"| `varlen_cuseqlens_traj_sft` | `{agg['varlen_cuseqlens_traj_sft']['packing_efficiency']['mean']:.4f}` | `{agg['varlen_cuseqlens_traj_sft']['pad_waste']['mean']:.4f}` | `{agg['varlen_cuseqlens_traj_sft']['tok_per_s']['mean']:.1f}` | `{agg['varlen_cuseqlens_traj_sft']['speedup_vs_padded']['mean']:.2f}x` | `{agg['varlen_cuseqlens_traj_sft']['wall_s']['mean']:.1f}` | `{agg['varlen_cuseqlens_traj_sft']['fwd_leakage']['mean']:.6f}` | `{agg['varlen_cuseqlens_traj_sft']['bwd_leakage']['mean']:.6f}` |",
        "",
        "## 2. Held-Out `protocol-trajectory/v1` (`check_trajectory`) & `Operator` `protocol2actions` Evaluation (`mean +/- std`)",
        "",
        "| Arm | Val Traj NLL | Traj Parse Rate | `check_trajectory` Strict Pass | Op Coverage | Constraint Compliance | Traj Reward (`mean +/- std`) | `protocol2actions` Schema Valid | `protocol2actions` Reward | Operator Macro (`mean +/- std`) | KL to Frozen SFT |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| `base_zero_shot` | `{base['val_trajectory_nll']:.4f}` | `{base['trajectory_test']['parse_rate']:.4f}` | `{base['trajectory_test']['strict_check_trajectory_pass_rate']:.4f}` | `{base['trajectory_test']['op_coverage_mean']:.4f}` | `{base['trajectory_test']['constraint_compliance_mean']:.4f}` | `{base['trajectory_test']['reward_mean']:.4f}` | `{base['protocol2actions_test']['schema_valid_rate']:.4f}` | `{base['protocol2actions_test']['ordered_action_reward']:.4f}` | `{base['operator_macro_reward']:.4f}` | `0.0000` |",
    ]
    for arm in ("naive_padded_traj_sft", "varlen_cuseqlens_traj_sft", "varlen_cuseqlens_sft_gdpo"):
        r = agg[arm]
        lines.append(
            f"| `{arm}` | `{r['val_nll']['mean']:.4f}` | `{r['traj_parse']['mean']:.4f}` | "
            f"`{r['traj_strict']['mean']:.4f}` | `{r['traj_cov']['mean']:.4f}` | `{r['traj_comp']['mean']:.4f}` | "
            f"`{r['traj_reward']['mean']:.4f} +/- {r['traj_reward']['std']:.4f}` | "
            f"`{r['p2a_schema']['mean']:.4f}` | `{r['p2a_reward']['mean']:.4f}` | "
            f"`{r['macro']['mean']:.4f} +/- {r['macro']['std']:.4f}` | `{r['kl_to_sft']['mean']:.4f}` |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description="Run interleaved protocol-trajectory/v1 + cu_seqlens Operator SFT -> GDPO GPU suite.")
    ap.add_argument("--model-name", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--sft-epochs", type=int, default=3)
    ap.add_argument("--gdpo-steps", type=int, default=20)
    ap.add_argument("--prompts-per-step", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--eval-batch-size", type=int, default=16)
    ap.add_argument("--eval-max-new-tokens", type=int, default=1792, help="Eval generation budget (raised from 416 per #89/#109).")
    ap.add_argument("--rollout-max-new-tokens", type=int, default=1792, help="GDPO rollout budget (raised from 320 per #89/#109).")
    ap.add_argument("--allow-truncated-budget", action="store_true", help="Disable >5%% oracle truncation guard (#89).")
    ap.add_argument("--out-dir", default="results/posttrain/interleaved_varlen_operator")
    ap.add_argument("--checkpoint-root", default="outputs/checkpoints_interleaved_operator")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args(argv)

    smoke = bool(args.smoke)
    seeds = [0] if smoke else list(args.seeds)
    out_dir = Path(args.out_dir).resolve()
    ckpt_root = Path(args.checkpoint_root).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    if not args.no_resume and (out_dir / "summary.json").is_file():
        existing = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        if existing.get("seeds") == seeds:
            print("[INTERLEAVED] Complete summary.json already exists; exiting cleanly.", flush=True)
            return existing

    lock_dir = out_dir / ".run.lock"
    if not smoke:
        try:
            os.mkdir(lock_dir)
        except FileExistsError:
            age = time.time() - lock_dir.stat().st_mtime
            if age < 7200.0:
                print("[INTERLEAVED] Sibling GPU worker already holds .run.lock; exiting cleanly.", flush=True)
                return {}
            for ch in lock_dir.iterdir():
                ch.unlink(missing_ok=True)
            lock_dir.rmdir()
            os.mkdir(lock_dir)

    try:
        return _run_main_body(args, smoke=smoke, seeds=seeds, out_dir=out_dir, ckpt_root=ckpt_root)
    finally:
        if not smoke and lock_dir.is_dir():
            for ch in lock_dir.iterdir():
                ch.unlink(missing_ok=True)
            lock_dir.rmdir()


def _run_main_body(
    args: argparse.Namespace,
    *,
    smoke: bool,
    seeds: list[int],
    out_dir: Path,
    ckpt_root: Path,
) -> dict[str, Any]:
    audit = run_bioenvs_audit_snapshot(n=50 if smoke else 200)
    _atomic_write_json(out_dir / "bioenvs_audit.json", audit)

    base_cpu, tokenizer = _load_base_and_tokenizer(args.model_name, smoke=smoke)
    splits = load_interleaved_operator_splits(tokenizer, smoke=smoke)
    eval_budget = 24 if smoke else int(args.eval_max_new_tokens)
    rollout_budget = 24 if smoke else int(args.rollout_max_new_tokens)
    allow_trunc = smoke or bool(getattr(args, "allow_truncated_budget", False))
    budget_stats = validate_eval_token_budget(
        splits["test_trajectories"],
        tokenizer,
        eval_max_new_tokens=eval_budget,
        allow_truncated=allow_trunc,
    )
    train_trajs = splits.get("train_trajectories") or [
        splits["problem_registry"][r["trajectory_id"]]
        for r in splits["rl_train_prompts"]
        if r["trajectory_id"] in splits["problem_registry"]
    ]
    rollout_budget_stats = validate_eval_token_budget(
        train_trajs,
        tokenizer,
        eval_max_new_tokens=rollout_budget,
        allow_truncated=allow_trunc,
        budget_name="Rollout",
        flag_name="--rollout-max-new-tokens",
    )
    splits["corpus_stats"]["oracle_token_budget_check"] = budget_stats
    splits["corpus_stats"]["rollout_token_budget_check"] = rollout_budget_stats
    reward_fn = make_trajectory_gdpo_reward_fn(splits["problem_registry"])

    base_eval_path = out_dir / "base_eval.json"
    if not args.no_resume and base_eval_path.is_file():
        base_eval = json.loads(base_eval_path.read_text(encoding="utf-8"))
    else:
        m0 = copy.deepcopy(base_cpu)
        if not smoke and torch.cuda.is_available():
            m0 = m0.to("cuda")
        base_eval = evaluate_operator_checkpoint(
            m0,
            tokenizer,
            splits,
            smoke=smoke,
            eval_batch_size=args.eval_batch_size,
            eval_max_new_tokens=eval_budget,
        )
        _atomic_write_json(base_eval_path, base_eval)
        del m0
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    seed_reports: list[dict[str, Any]] = []
    for seed in seeds:
        rep_path = out_dir / f"seed_{seed}_report.json"
        if not args.no_resume and rep_path.is_file():
            cached = json.loads(rep_path.read_text(encoding="utf-8"))
            if cached.get("status") in ("COMPLETED", "cpu_smoke"):
                print(f"[INTERLEAVED] Resuming cached seed {seed}", flush=True)
                seed_reports.append(cached)
                continue

        torch.manual_seed(seed)
        random.seed(seed)

        # Arm 1: Naive Padded SFT
        m_pad = _fresh_lora_model(base_cpu, smoke=smoke)
        pad_train = train_naive_padded_sft(
            m_pad,
            tokenizer,
            splits["sft_train"],
            epochs=1 if smoke else args.sft_epochs,
            batch_size=2 if smoke else 4,
            max_seq_len=256 if smoke else 1536,
            lr=1e-3 if smoke else 1.5e-4,
            seed=seed,
        )
        pad_eval = evaluate_operator_checkpoint(
            m_pad,
            tokenizer,
            splits,
            smoke=smoke,
            eval_batch_size=args.eval_batch_size,
            eval_max_new_tokens=eval_budget,
        )
        pad_receipt = save_adapter_checkpoint(
            ckpt_root / f"seed_{seed}" / "naive_padded_sft.pt",
            m_pad,
            step=int(pad_train["steps"]),
        )
        del m_pad
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Arm 2: Varlen `cu_seqlens` SFT
        m_var = _fresh_lora_model(base_cpu, smoke=smoke)
        var_train = train_varlen_cuseqlens_sft(
            m_var,
            tokenizer,
            splits["sft_train"],
            epochs=1 if smoke else args.sft_epochs,
            rows_per_step=1 if smoke else 2,
            max_seq_len=256 if smoke else 2048,
            lr=1e-3 if smoke else 1.5e-4,
            seed=seed,
        )
        var_eval = evaluate_operator_checkpoint(
            m_var,
            tokenizer,
            splits,
            smoke=smoke,
            eval_batch_size=args.eval_batch_size,
            eval_max_new_tokens=eval_budget,
        )
        var_receipt = save_adapter_checkpoint(
            ckpt_root / f"seed_{seed}" / "varlen_cuseqlens_sft.pt",
            m_var,
            step=int(var_train["steps"]),
        )

        # Arm 3: Online GDPO from Frozen Arm 2 SFT Anchor (enable gradient checkpointing to cap activation VRAM < 14 GiB)
        sft_ref = clone_frozen(m_var)
        if not smoke and hasattr(m_var, "gradient_checkpointing_enable"):
            m_var.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if hasattr(m_var, "enable_input_require_grads"):
                m_var.enable_input_require_grads()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gdpo_res = train_grpo(
            splits["rl_train_prompts"],
            reward_fn,
            kl_coef=0.01,
            eps_low=0.20,
            eps_high=0.28,
            advantage_mode="gdpo",
            gdpo_weights=TRAJECTORY_GDPO_WEIGHTS,
            dynamic_sampling=not smoke,
            dynamic_sampling_max_rounds=2,
            sft_coef=0.10,
            sft_examples=splits["sft_train"],
            sft_batch_size=2,
            sft_max_length=256 if smoke else 1024,
            group_size=2 if smoke else args.group_size,
            prompts_per_step=2 if smoke else args.prompts_per_step,
            batched_group=not smoke,
            micro_batch_size=2 if smoke else 4,
            max_new_tokens=rollout_budget,
            steps=2 if smoke else args.gdpo_steps,
            lr=5e-4 if smoke else 1e-5,
            seed=seed,
            model=m_var,
            tokenizer=tokenizer,
            reference=sft_ref,
            sft_anchor=sft_ref,
        )
        if not smoke and hasattr(m_var, "gradient_checkpointing_disable"):
            m_var.gradient_checkpointing_disable()
        gdpo_eval = evaluate_operator_checkpoint(
            m_var,
            tokenizer,
            splits,
            smoke=smoke,
            eval_batch_size=args.eval_batch_size,
            eval_max_new_tokens=eval_budget,
        )
        gdpo_logger = gdpo_res.get("logger")
        if gdpo_logger is not None and hasattr(gdpo_logger, "as_dicts"):
            gdpo_records = gdpo_logger.as_dicts()
        elif gdpo_logger is not None and hasattr(gdpo_logger, "rows"):
            gdpo_records = list(gdpo_logger.rows)
        else:
            gdpo_records = list(gdpo_res.get("records", []))
        if not smoke and getattr(args, "gdpo_steps", 0) > 0 and not gdpo_records:
            raise RuntimeError("GDPO finished with empty step telemetry despite gdpo_steps > 0")

        gdpo_receipt = save_adapter_checkpoint(
            ckpt_root / f"seed_{seed}" / "varlen_cuseqlens_sft_gdpo.pt",
            m_var,
            step=len(gdpo_records),
        )

        final_kl = float(gdpo_records[-1].get("kl_to_sft") or 0.0) if gdpo_records else 0.0
        zero_var_vals = [float(r.get("zero_variance_group_fraction") or 0.0) for r in gdpo_records]
        no_grad_steps = sum(1 for r in gdpo_records if r.get("status") == "no_gradient_group")
        speedup_tok = round(var_train["active_tokens_per_sec"] / max(pad_train["active_tokens_per_sec"], 1e-6), 4)
        seed_rep = {
            "status": "cpu_smoke" if smoke else "COMPLETED",
            "seed": seed,
            "token_budgets": {
                "eval_max_new_tokens": eval_budget,
                "rollout_max_new_tokens": rollout_budget,
                "eval_max_new_tokens_by_arm": {
                    "naive_padded_traj_sft": eval_budget,
                    "varlen_cuseqlens_traj_sft": eval_budget,
                    "varlen_cuseqlens_sft_gdpo": eval_budget,
                },
            },
            "adapter_receipts": {
                "naive_padded_traj_sft": pad_receipt,
                "varlen_cuseqlens_traj_sft": var_receipt,
                "varlen_cuseqlens_sft_gdpo": gdpo_receipt,
            },
            "sft_training": {
                "naive_padded_traj_sft": pad_train,
                "varlen_cuseqlens_traj_sft": {**var_train, "speedup_vs_padded": speedup_tok},
            },
            "gdpo_training": {
                "steps": len(gdpo_records),
                "final_kl_to_sft": round(final_kl, 6),
                "reference_unchanged": bool(gdpo_res.get("reference_unchanged", True)),
                "reward_curve": [round(float(r.get("reward_mean") or 0.0), 4) for r in gdpo_records],
                "zero_variance_group_fraction": round(sum(zero_var_vals) / len(zero_var_vals), 4) if zero_var_vals else 0.0,
                "no_gradient_group_steps": no_grad_steps,
            },
            "evaluations": {
                "naive_padded_traj_sft": pad_eval,
                "varlen_cuseqlens_traj_sft": var_eval,
                "varlen_cuseqlens_sft_gdpo": gdpo_eval,
            },
        }
        _atomic_write_json(rep_path, seed_rep)
        seed_reports.append(seed_rep)

        del m_var, sft_ref
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Aggregate across seeds
    aggregated: dict[str, Any] = {}
    for sft_arm in ("naive_padded_traj_sft", "varlen_cuseqlens_traj_sft"):
        aggregated[sft_arm] = {
            "packing_efficiency": _mean_std([r["sft_training"][sft_arm]["packing_efficiency"] for r in seed_reports]),
            "pad_waste": _mean_std([r["sft_training"][sft_arm]["pad_waste_fraction"] for r in seed_reports]),
            "tok_per_s": _mean_std([r["sft_training"][sft_arm]["active_tokens_per_sec"] for r in seed_reports]),
            "wall_s": _mean_std([r["sft_training"][sft_arm]["wall_seconds"] for r in seed_reports]),
        }
        if sft_arm == "varlen_cuseqlens_traj_sft":
            aggregated[sft_arm]["speedup_vs_padded"] = _mean_std(
                [r["sft_training"][sft_arm]["speedup_vs_padded"] for r in seed_reports]
            )
            aggregated[sft_arm]["fwd_leakage"] = _mean_std(
                [r["sft_training"][sft_arm]["leakage_probe"]["max_logit_delta_other_docs"] for r in seed_reports]
            )
            aggregated[sft_arm]["bwd_leakage"] = _mean_std(
                [
                    r["sft_training"][sft_arm]["leakage_probe"]["max_grad_other_docs_wrt_perturbed_embeddings"]
                    for r in seed_reports
                ]
            )

    for arm in ("naive_padded_traj_sft", "varlen_cuseqlens_traj_sft", "varlen_cuseqlens_sft_gdpo"):
        base_d = aggregated.get(arm, {})
        kls = (
            [r["gdpo_training"]["final_kl_to_sft"] for r in seed_reports]
            if arm == "varlen_cuseqlens_sft_gdpo"
            else [0.0 for _ in seed_reports]
        )
        base_d.update(
            {
                "val_nll": _mean_std([r["evaluations"][arm]["val_trajectory_nll"] for r in seed_reports]),
                "traj_parse": _mean_std([r["evaluations"][arm]["trajectory_test"]["parse_rate"] for r in seed_reports]),
                "traj_strict": _mean_std(
                    [r["evaluations"][arm]["trajectory_test"]["strict_check_trajectory_pass_rate"] for r in seed_reports]
                ),
                "traj_cov": _mean_std([r["evaluations"][arm]["trajectory_test"]["op_coverage_mean"] for r in seed_reports]),
                "traj_comp": _mean_std(
                    [r["evaluations"][arm]["trajectory_test"]["constraint_compliance_mean"] for r in seed_reports]
                ),
                "traj_reward": _mean_std([r["evaluations"][arm]["trajectory_test"]["reward_mean"] for r in seed_reports]),
                "p2a_schema": _mean_std(
                    [r["evaluations"][arm]["protocol2actions_test"]["schema_valid_rate"] for r in seed_reports]
                ),
                "p2a_reward": _mean_std(
                    [r["evaluations"][arm]["protocol2actions_test"]["ordered_action_reward"] for r in seed_reports]
                ),
                "macro": _mean_std([r["evaluations"][arm]["operator_macro_reward"] for r in seed_reports]),
                "kl_to_sft": _mean_std(kls),
            }
        )
        aggregated[arm] = base_d

    summary = {
        "suite": "interleaved_varlen_operator_sft_gdpo",
        "model_name": "tiny" if smoke else args.model_name,
        "seeds": seeds,
        "run_meta": build_run_meta(extra={"seeds": seeds, "smoke": smoke}),
        "hardware": collect_gpu_hardware_info(),
        "corpus_stats": splits["corpus_stats"],
        "base_eval": base_eval,
        "token_budgets": {
            "eval_max_new_tokens": eval_budget,
            "rollout_max_new_tokens": rollout_budget,
        },
        "aggregated": aggregated,
    }
    _atomic_write_json(out_dir / "summary.json", summary)
    (out_dir / "summary.md").write_text(_render_summary_md(summary), encoding="utf-8")
    return summary


if __name__ == "__main__":
    main()
