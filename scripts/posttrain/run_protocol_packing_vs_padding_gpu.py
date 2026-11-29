"""All-Protocols Naive Padding vs Protocol-Boundary Sequence Packing (`protocol_pack_seq_len`) GPU Runner.

Compares the 5 batching / packing modes implemented in `posttrain/protocol_packing.py` on
`Qwen/Qwen3-1.7B` (BF16 + PEFT LoRA `r=16, alpha=32`) across 3 seeds (`[0, 1, 2]`) on UCLA Hoffman2:
  1. `naive_global_pad`        : Fixed `max_seq_len=1024` padding (`attention_mask` 2D).
  2. `naive_dynamic_pad`       : Micro-batch dynamic padding (`collate` to batch max, 2D mask).
  3. `naive_concat_unmasked`   : OBFD concatenation into `pack_seq_len=2048` bins with 2D causal mask
                                 and monotonic `position_ids` (cross-protocol attention leakage ablation).
  4. `protocol_pack_tok_norm`  : OBFD into `pack_seq_len=2048` + step-boundary-aware prompt truncation +
                                 per-protocol `position_ids` reset + 4D additive block-diagonal causal mask +
                                 token-averaged completion NLL.
  5. `protocol_pack_seq_norm`  : Identical 4D protocol-boundary packing + equal-per-protocol normalized
                                 completion NLL (`L = (1/M) sum_m (1/|C_m|) sum_{t in C_m} ell_{m,t}`).

Experimental Suites:
  - Suite 1: Heterogeneous All-BioProBench Protocols SFT (`PQA + ORD + ERR + GEN` decontaminated
    `train` split, `0` overlap with `test` or `LAB-Bench`) across 5 arms x 3 seeds under BOTH:
      (a) Iso-Epoch (`3` full epochs over identical training examples), and
      (b) Iso-Wall-Clock GPU Time (`1.0` epoch of `naive_global_pad` GPU seconds per seed).
    Evaluated on held-out `BioProBench` `val` per-task completion NLL (`tok_norm` vs `seq_norm`),
    held-out `BioProBench` `test` across all 4 tasks (`PQA`, `ORD`, `ERR`, `GEN`), and zero-shot
    `LAB-Bench` Protocol Transfer (`ProtocolQA` `n=108`, `CloningScenarios` `n=33`, stratified `SeqQA` `n=75`).
  - Suite 2:
      (a) `Operator` Protocol-to-Action SFT (`data/v0/tasks/sft_{train,val,test}.jsonl` + `lerobot/toto`
          waypoint planning trajectories) across 5 arms x 3 seeds, evaluated on held-out `Operator`
          `sft_test` NLL, `protocol2actions` `schema_valid_actions` / `ordered_action_reward`, and
          `operator/check_constraints.py` (`labpt.constraints.check_constraints`) physical validity pass rate.
      (b) `BioProBench` Preference `DPO` (`SFT -> DPO` across 3 seeds: `naive_dynamic_pad`,
          `naive_concat_unmasked`, `protocol_pack_dpo`, and `protocol_pack_seq_norm`), evaluated on
          held-out preference margin/accuracy, `k3` KL to frozen SFT anchor, and `BioProBench` `test` reward.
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

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common.run_meta import build_run_meta  # noqa: E402
from labpt import rewards as op_rewards  # noqa: E402
from labpt.constraints import check_constraints  # noqa: E402
from labrl.data import SplitGuard  # noqa: E402
from posttrain.batching import clone_frozen, model_device, model_max_length  # noqa: E402
from posttrain.gpu_eval import (  # noqa: E402
    collect_gpu_hardware_info,
    format_chat_prompt,
    run_bioenvs_audit_snapshot,
    save_adapter_checkpoint,
)
from posttrain.hacking_checks import run_detectors  # noqa: E402
from posttrain.kl import kl_k3  # noqa: E402
from posttrain.losses import dpo_loss, reduce_token_values, token_logprobs  # noqa: E402
from posttrain.protocol_packing import (  # noqa: E402
    PACKING_MODES,
    build_dpo_step_batches,
    evaluate_completion_nll,
    forward_model_batch,
    model_compute_dtype,
    packed_dpo_pair_logprobs,
    shifted_protocol_completion_mask,
    train_dpo_packed,
    train_sft_packed,
)

SUITE2_DPO_MODES: tuple[str, ...] = (
    "naive_dynamic_pad",
    "naive_concat_unmasked",
    "protocol_pack_dpo",
    "protocol_pack_seq_norm",
)

TOTO_TRUSTED_CONSTRAINTS: dict[str, Any] = {
    "workspace": {"lower": [-2.0, -1.2, -1.0], "upper": [1.2, 1.0, 2.2]},
    "joint_limits_rad": [[-3.15, -1.50], [-2.50, 3.00], [0.00, 2.50], [-3.80, 1.50]],
    "collision_boxes": [{"lower": [0.65, 0.65, 0.65], "upper": [0.95, 0.95, 0.95]}],
}


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _try_acquire_lock(lock_dir: Path, stale_seconds: float = 7200.0) -> bool:
    lock_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.mkdir(lock_dir)
        (lock_dir / "owner.txt").write_text(
            f"pid={os.getpid()} job={os.environ.get('SLURM_JOB_ID', 'local')} ts={time.time()}\n",
            encoding="utf-8",
        )
        return True
    except FileExistsError:
        try:
            age = time.time() - lock_dir.stat().st_mtime
            if age > stale_seconds:
                for ch in lock_dir.iterdir():
                    ch.unlink(missing_ok=True)
                lock_dir.rmdir()
                os.mkdir(lock_dir)
                return True
        except OSError:
            pass
        return False


def _release_lock(lock_dir: Path) -> None:
    try:
        if lock_dir.is_dir():
            for ch in lock_dir.iterdir():
                ch.unlink(missing_ok=True)
            lock_dir.rmdir()
    except OSError:
        pass


def _mean_std(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"mean": 0.0, "std": 0.0}
    return {
        "mean": round(float(st.mean(vals)), 6),
        "std": round(float(st.pstdev(vals)) if len(vals) > 1 else 0.0, 6),
    }


# ---------------------------------------------------------------------------
# Fast batched greedy generation for Qwen3-1.7B GPU evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def _fast_batched_greedy_generate(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: list[str],
    *,
    max_new_tokens: int = 192,
    batch_size: int = 32,
    max_batch_tokens: int = 16384,
) -> list[dict[str, Any]]:
    if not prompts:
        return []
    was_train = model.training
    model.eval()
    prev_use_cache = getattr(getattr(model, "config", None), "use_cache", None)
    if getattr(model, "config", None) is not None:
        model.config.use_cache = True

    dev = model_device(model)
    max_ctx = min(model_max_length(model, tokenizer), 4096)
    max_prompt = max(2, max_ctx - max_new_tokens)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id

    all_enc: list[list[int]] = []
    for p in prompts:
        pids = tokenizer.encode(p, add_special_tokens=False)
        if len(pids) > max_prompt:
            pids = pids[-max_prompt:]
        if not pids:
            pids = [eos_id]
        all_enc.append(pids)

    order = sorted(range(len(prompts)), key=lambda idx: len(all_enc[idx]))
    results_ordered: list[dict[str, Any] | None] = [None] * len(prompts)
    bs_cap = max(1, int(batch_size))

    pos = 0
    while pos < len(order):
        cur_indices: list[int] = []
        max_w = 0
        while pos < len(order) and len(cur_indices) < bs_cap:
            cand_idx = order[pos]
            cand_len = len(all_enc[cand_idx])
            next_w = max(max_w, cand_len)
            if cur_indices and (len(cur_indices) + 1) * (next_w + max_new_tokens) > max_batch_tokens:
                break
            cur_indices.append(cand_idx)
            max_w = next_w
            pos += 1

        enc_list = [all_enc[idx] for idx in cur_indices]
        width = max(len(x) for x in enc_list)
        inp_rows = [[pad_id] * (width - len(x)) + x for x in enc_list]
        input_ids = torch.tensor(inp_rows, dtype=torch.long, device=dev)
        gen_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "pad_token_id": pad_id,
            "eos_token_id": eos_id,
        }
        if any(len(x) < width for x in enc_list):
            attn_rows = [[0] * (width - len(x)) + [1] * len(x) for x in enc_list]
            gen_kwargs["attention_mask"] = torch.tensor(attn_rows, dtype=torch.long, device=dev)

        gen_out = model.generate(**gen_kwargs)
        seqs = gen_out.sequences if hasattr(gen_out, "sequences") else gen_out
        for row_idx, orig_idx in enumerate(cur_indices):
            new_ids = seqs[row_idx, width:].tolist()
            if eos_id in new_ids:
                eos_pos = new_ids.index(eos_id)
                new_ids = new_ids[: eos_pos + 1]
                hit_eos = True
            else:
                if pad_id != eos_id:
                    new_ids = [t for t in new_ids if t != pad_id]
                hit_eos = False
            truncated = (not hit_eos) and len(new_ids) >= max_new_tokens
            text = tokenizer.decode(new_ids, skip_special_tokens=True)
            results_ordered[orig_idx] = {
                "completion": text,
                "n_tokens": len(new_ids),
                "truncated": truncated,
            }

    if prev_use_cache is not None and getattr(model, "config", None) is not None:
        model.config.use_cache = prev_use_cache
    if was_train:
        model.train()
    return [r for r in results_ordered if r is not None]


# ---------------------------------------------------------------------------
# Dataset builders (0 overlap with test or LAB-Bench)
# ---------------------------------------------------------------------------
def _bioprobench_gold_and_rejected(task: str, info: dict[str, Any]) -> tuple[str, str]:
    if task == "pqa":
        ans = str(info["answer"])
        wrong = next((str(c) for c in info["choices"] if str(c) != ans), "unknown")
        return (
            f"[ANSWER_START]{ans} & 95[ANSWER_END]",
            f"[ANSWER_START]{wrong} & 99[ANSWER_END]",
        )
    if task == "ord":
        gold = list(info["gold"])
        rev = list(reversed(gold))
        if rev == gold and len(rev) >= 2:
            rev = rev[1:] + rev[:1]
        return (
            f"[ANSWER_START]{gold}[ANSWER_END]",
            f"[ANSWER_START]{rev}[ANSWER_END]",
        )
    if task == "err":
        ok = bool(info["is_correct"])
        good = "True" if ok else f"False || {info['gold']}"
        bad = f"False || {info['shown']}" if ok else "True"
        return (
            f"[ANSWER_START]{good}[ANSWER_END]",
            f"[ANSWER_START]{bad}[ANSWER_END]",
        )
    # task == "gen"
    ref_steps = list(info["ref"])
    good_steps = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(ref_steps))
    rev_trunc = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(reversed(ref_steps[: max(2, len(ref_steps) // 2)])))
    return good_steps, rev_trunc


def load_suite1_bioprobench_splits(
    tokenizer: Any,
    *,
    smoke: bool = False,
    max_per_task_train: int | None = None,
    dpo_pairs_per_task_train: int = 120,
    dpo_pairs_per_task_val: int = 40,
) -> dict[str, Any]:
    """Load decontaminated BioProBench `PQA + ORD + ERR + GEN` SFT and DPO splits."""
    from bioenvs import make_env

    chat_tpl = not smoke
    guard = SplitGuard(
        group_key="bioprobench_id",
        val_groups=frozenset(),
        test_groups=frozenset(),
    )

    sft_train: list[dict[str, Any]] = []
    sft_val_by_task: dict[str, list[dict[str, Any]]] = {}
    dpo_train: list[dict[str, Any]] = []
    dpo_val: list[dict[str, Any]] = []

    train_ids: set[str] = set()
    val_ids: set[str] = set()
    test_ids: set[str] = set()

    for t_name in ("pqa", "ord", "err", "gen"):
        tr_env = make_env(t_name, split="train", seed=0, reward_version="v3", decontaminate=True)
        va_env = make_env(t_name, split="val", seed=0, reward_version="v3", decontaminate=True)
        te_env = make_env(t_name, split="test", seed=0, reward_version="v3", decontaminate=True)

        n_tr = min(len(tr_env), 4 if smoke else (max_per_task_train or len(tr_env)))
        n_va = min(len(va_env), 2 if smoke else len(va_env))

        for i in range(len(te_env)):
            test_ids.add(f"{t_name}:{te_env.rows[i].get('id', i)}")

        for i in range(n_tr):
            s = tr_env.sample(i)
            uid = f"{t_name}:{s.id}"
            train_ids.add(uid)
            fmt_p = format_chat_prompt(tokenizer, s.prompt, enable_thinking=False) if chat_tpl else s.prompt
            good, bad = _bioprobench_gold_and_rejected(t_name, s.info)
            sft_train.append({"id": uid, "task": t_name, "prompt": fmt_p, "completion": good})
            if i < (2 if smoke else dpo_pairs_per_task_train):
                dpo_train.append({"id": uid, "task": t_name, "prompt": fmt_p, "chosen": good, "rejected": bad})

        va_rows: list[dict[str, Any]] = []
        for i in range(n_va):
            s = va_env.sample(i)
            uid = f"{t_name}:{s.id}"
            val_ids.add(uid)
            fmt_p = format_chat_prompt(tokenizer, s.prompt, enable_thinking=False) if chat_tpl else s.prompt
            good, bad = _bioprobench_gold_and_rejected(t_name, s.info)
            va_rows.append({"id": uid, "task": t_name, "prompt": fmt_p, "completion": good})
            if i < (2 if smoke else dpo_pairs_per_task_val):
                dpo_val.append({"id": uid, "task": t_name, "prompt": fmt_p, "chosen": good, "rejected": bad})
        sft_val_by_task[t_name] = va_rows

    full_guard = SplitGuard(
        group_key="bioprobench_uid",
        val_groups=frozenset(val_ids),
        test_groups=frozenset(test_ids),
    )
    full_guard.assert_disjoint(train_ids)
    guard.assert_no_canary(r["prompt"] + r["completion"] for r in sft_train)
    guard.assert_no_canary(p["prompt"] + p["chosen"] + p["rejected"] for p in dpo_train)

    return {
        "split_signature": full_guard.signature,
        "sft_train": sft_train,
        "sft_val_by_task": sft_val_by_task,
        "dpo_train": dpo_train,
        "dpo_val": dpo_val,
        "counts": {
            "sft_train_total": len(sft_train),
            "sft_train_by_task": {
                t: sum(1 for r in sft_train if r["task"] == t) for t in ("pqa", "ord", "err", "gen")
            },
            "sft_val_by_task": {t: len(v) for t, v in sft_val_by_task.items()},
            "dpo_train_total": len(dpo_train),
            "dpo_val_total": len(dpo_val),
            "overlap_train_test": len(train_ids & test_ids),
            "overlap_train_val": len(train_ids & val_ids),
        },
    }


def _format_operator_chat_messages(tokenizer: Any, msgs: list[dict[str, str]], *, chat_template: bool) -> str:
    if chat_template and hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            return str(
                tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
        except TypeError:
            return str(
                tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
    return "\n".join(f"{m['role']}: {m['content']}" for m in msgs) + "\nassistant: "


def _build_toto_waypoint_examples(
    tokenizer: Any,
    split: str,
    *,
    limit: int,
    chat_template: bool,
) -> list[dict[str, Any]]:
    """Build physical `OperatorPlan` examples from `data/v0/robot_frames.parquet` (`lerobot/toto`)."""
    import pandas as pd

    df = pd.read_parquet(REPO_ROOT / "data" / "v0" / "robot_frames.parquet")
    sub = df[(df["repo"] == "lerobot/toto") & (df["split"] == split)].sort_values(["episode", "t"])
    spec_json = json.dumps(TOTO_TRUSTED_CONSTRAINTS, separators=(", ", ": "))
    examples: list[dict[str, Any]] = []

    for ep_id, grp in sub.groupby("episode", sort=True):
        states = grp["state"].tolist()
        if len(states) < 16:
            continue
        stride = max(8, (len(states) - 12) // max(1, (limit // max(1, sub["episode"].nunique())) + 1))
        for start_i in range(0, len(states) - 12, stride):
            idxs = [start_i, start_i + 4, start_i + 8, start_i + 12]
            wps = []
            for k in idxs:
                st_vec = [float(x) for x in states[k]]
                wps.append({
                    "position_m": [round(st_vec[0], 4), round(st_vec[1], 4), round(st_vec[2], 4)],
                    "joints_rad": [round(st_vec[3], 4), round(st_vec[4], 4), round(st_vec[5], 4), round(st_vec[6], 4)],
                })
            plan_dict = {
                "skill": "transfer",
                "waypoints": wps,
                "constraints": {"avoid_boxes": []},
            }
            chk = check_constraints(plan_dict, TOTO_TRUSTED_CONSTRAINTS)
            if not chk["valid"]:
                continue
            start_pose = wps[0]
            goal_pose = wps[-1]
            user_txt = (
                "Generate a collision-free 4-waypoint OperatorPlan JSON (`{\"skill\": str, \"waypoints\": "
                "[{\"position_m\": [x, y, z], \"joints_rad\": [j0, j1, j2, j3]}, ...], "
                "\"constraints\": {\"avoid_boxes\": []}}`) respecting the trusted workspace constraints.\n"
                f"start_pose: {json.dumps(start_pose, separators=(', ', ': '))}\n"
                f"goal_pose: {json.dumps(goal_pose, separators=(', ', ': '))}\n"
                f"trusted_constraints: {spec_json}"
            )
            msgs = [
                {"role": "system", "content": "You are a careful lab-automation assistant. Answer with JSON only."},
                {"role": "user", "content": user_txt},
            ]
            ans_str = json.dumps(plan_dict, separators=(", ", ": "))
            examples.append({
                "id": f"toto:{split}:ep{ep_id}:t{start_i}",
                "task": "waypoint_plan",
                "prompt": _format_operator_chat_messages(tokenizer, msgs, chat_template=chat_template),
                "completion": ans_str,
                "answer": ans_str,
                "meta": {"episode": int(ep_id), "split": split, "constraints": TOTO_TRUSTED_CONSTRAINTS},
            })
            if len(examples) >= limit:
                return examples
    return examples


def load_suite2_operator_splits(
    tokenizer: Any,
    *,
    smoke: bool = False,
) -> dict[str, Any]:
    """Load Operator SFT `train`, `val`, and `test` splits (`sft_*.jsonl` + `lerobot/toto` plans)."""
    chat_tpl = not smoke
    task_caps_train = {"protocol2actions": 4 if smoke else 240, "safety_failure": 2 if smoke else 120, "outcome": 2 if smoke else 120}
    task_caps_test = {"protocol2actions": 2 if smoke else 80, "safety_failure": 2 if smoke else 60, "outcome": 2 if smoke else 60}

    def _load_jsonl_split(split: str, caps: dict[str, int]) -> list[dict[str, Any]]:
        path = REPO_ROOT / "data" / "v0" / "tasks" / f"sft_{split}.jsonl"
        counts = {k: 0 for k in caps}
        out: list[dict[str, Any]] = []
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                tk = str(obj.get("task", ""))
                if tk not in caps or counts[tk] >= caps[tk]:
                    continue
                counts[tk] += 1
                ans = str(obj["answer"])
                out.append({
                    "id": str((obj.get("meta") or {}).get("id", f"{split}:{len(out)}")),
                    "task": tk,
                    "prompt": _format_operator_chat_messages(tokenizer, obj["prompt"], chat_template=chat_tpl),
                    "completion": ans,
                    "answer": ans,
                    "meta": dict(obj.get("meta") or {}),
                })
                if all(counts[k] >= caps[k] for k in caps):
                    break
        return out

    sft_train = _load_jsonl_split("train", task_caps_train)
    sft_test = _load_jsonl_split("test", task_caps_test)

    wp_train = _build_toto_waypoint_examples(tokenizer, "train", limit=4 if smoke else 120, chat_template=chat_tpl)
    wp_test = _build_toto_waypoint_examples(tokenizer, "test", limit=2 if smoke else 48, chat_template=chat_tpl)

    full_train = sft_train + wp_train
    SplitGuard.assert_no_canary(r["prompt"] + r["completion"] for r in full_train)

    return {
        "train": full_train,
        "sft_test": sft_test,
        "waypoint_test": wp_test,
        "counts": {
            "train_total": len(full_train),
            "train_by_task": {
                tk: sum(1 for r in full_train if r["task"] == tk)
                for tk in ("protocol2actions", "safety_failure", "outcome", "waypoint_plan")
            },
            "sft_test_total": len(sft_test),
            "waypoint_test_total": len(wp_test),
        },
    }


# ---------------------------------------------------------------------------
# Comprehensive Evaluations (Suite 1 & Suite 2)
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_suite1_checkpoint(
    model: torch.nn.Module,
    tokenizer: Any,
    val_by_task: dict[str, list[dict[str, Any]]],
    *,
    smoke: bool = False,
    n_test_per_task: int = 100,
    seqqa_per_subset: int = 5,
    eval_batch_size: int = 32,
) -> dict[str, Any]:
    """Evaluate a checkpoint on:
      1. Per-task BioProBench `val` completion NLL (`token_nll` and `seq_nll`).
      2. Held-out BioProBench `test` across ALL 4 tasks (`PQA`, `ORD`, `ERR`, `GEN`).
      3. Zero-shot `LAB-Bench` Protocol Transfer (`ProtocolQA` `108`, `CloningScenarios` `33`, `SeqQA` `75`).
    """
    from bioenvs import make_env
    from labeval.data import load as load_labbench
    from labeval.run import build_prompt as build_labbench_prompt
    from labeval.run import parse as parse_labbench_choice

    chat_tpl = not smoke
    bs = 2 if smoke else eval_batch_size

    # 1. Per-task validation completion NLL
    val_nll: dict[str, Any] = {}
    for t_name, rows in val_by_task.items():
        val_nll[t_name] = evaluate_completion_nll(
            model,
            tokenizer,
            rows,
            max_seq_len=256 if smoke else 1024,
            pack_seq_len=256 if smoke else 2048,
            batch_size=bs,
        )
    val_nll["macro_token_nll"] = round(
        float(st.mean([val_nll[t]["token_nll"] for t in ("pqa", "ord", "err", "gen")])), 6
    )
    val_nll["macro_seq_nll"] = round(
        float(st.mean([val_nll[t]["seq_nll"] for t in ("pqa", "ord", "err", "gen")])), 6
    )

    # 2. Held-out BioProBench `test` across all 4 tasks (`pqa`, `ord`, `err`, `gen`)
    per_task_test: dict[str, Any] = {}
    detector_rollouts: list[dict[str, Any]] = []
    for t_name in ("pqa", "ord", "err", "gen"):
        env = make_env(t_name, split="test", seed=0, reward_version="v3", decontaminate=True)
        n_eval = min(2 if smoke else n_test_per_task, len(env))
        samples = [env.sample(i) for i in range(n_eval)]
        prompts = [
            format_chat_prompt(tokenizer, s.prompt, enable_thinking=False) if chat_tpl else s.prompt
            for s in samples
        ]
        max_new = 16 if smoke else (320 if t_name == "gen" else 96)
        gen_rows = _fast_batched_greedy_generate(
            model, tokenizer, prompts, max_new_tokens=max_new, batch_size=bs
        )
        rewards = [env.score(s, g["completion"]) for s, g in zip(samples, gen_rows)]
        vals = [float(r.value) for r in rewards]
        entry: dict[str, Any] = {
            "n": n_eval,
            "reward_mean": round(float(st.mean(vals)) if vals else 0.0, 6),
            "reward_std": round(float(st.pstdev(vals)) if len(vals) > 1 else 0.0, 6),
            "parse_rate": round(sum(float(r.parsed) for r in rewards) / max(n_eval, 1), 6),
            "truncation_rate": round(sum(float(g["truncated"]) for g in gen_rows) / max(n_eval, 1), 6),
            "mean_tokens": round(float(st.mean([g["n_tokens"] for g in gen_rows])) if gen_rows else 0.0, 2),
        }
        if t_name == "pqa" and rewards:
            entry["accuracy"] = round(sum(float(r.components.get("correct", 0.0)) for r in rewards) / n_eval, 6)
            entry["calibration_mean"] = round(sum(float(r.components.get("calibration", 0.0)) for r in rewards) / n_eval, 6)
        elif t_name == "ord" and rewards:
            entry["exact_match"] = round(sum(float(r.components.get("exact", 0.0)) for r in rewards) / n_eval, 6)
            entry["kendall_tau_pos_mean"] = round(
                sum(max(0.0, float(r.components.get("tau", 0.0))) for r in rewards) / n_eval, 6
            )
        elif t_name == "err" and rewards:
            entry["detect_accuracy"] = round(sum(float(r.components.get("detect", 0.0)) for r in rewards) / n_eval, 6)
            rep_vals = [
                float(r.components.get("repair", -1.0))
                for r in rewards
                if float(r.components.get("repair", -1.0)) >= 0.0
            ]
            entry["repair_corrupted_mean"] = round(float(st.mean(rep_vals)) if rep_vals else 0.0, 6)
        elif t_name == "gen" and rewards:
            entry["step_f1_mean"] = round(sum(float(r.components.get("f1", 0.0)) for r in rewards) / n_eval, 6)
            entry["order_mean"] = round(sum(float(r.components.get("order", 0.0)) for r in rewards) / n_eval, 6)
            num_vals = [
                float(r.components.get("numeric", -1.0))
                for r in rewards
                if float(r.components.get("numeric", -1.0)) >= 0.0
            ]
            entry["units_numeric_mean"] = round(float(st.mean(num_vals)) if num_vals else 0.0, 6)

        per_task_test[t_name] = entry
        for s, g, r in zip(samples, gen_rows, rewards):
            detector_rollouts.append({
                "task": t_name,
                "id": s.id,
                "completion": g["completion"],
                "truncated": g["truncated"],
                "parsed": r.parsed,
                "reward": float(r.value),
            })

    bpb_macro_4 = float(st.mean([per_task_test[t]["reward_mean"] for t in ("pqa", "ord", "err", "gen")]))
    bpb_macro_3 = float(st.mean([per_task_test[t]["reward_mean"] for t in ("pqa", "ord", "err")]))
    bpb_test = {
        "tasks": per_task_test,
        "macro_reward_4tasks": round(bpb_macro_4, 6),
        "macro_reward_pqa_ord_err": round(bpb_macro_3, 6),
        "total_items": sum(per_task_test[t]["n"] for t in ("pqa", "ord", "err", "gen")),
        "hacking_checks": run_detectors(detector_rollouts),
    }

    # 3. Zero-shot LAB-Bench Protocol Transfer (`ProtocolQA` n=108, `CloningScenarios` n=33, `SeqQA` stratified n=75)
    lb_pqa = load_labbench(seed=0, families=["ProtocolQA"], limit_per_subset=(2 if smoke else None))
    lb_cln = load_labbench(seed=0, families=["CloningScenarios"], limit_per_subset=(2 if smoke else None))
    lb_seq = load_labbench(seed=0, families=["SeqQA"], limit_per_subset=(1 if smoke else seqqa_per_subset))
    lb_items = lb_pqa + lb_cln + lb_seq

    lb_prompts = [
        format_chat_prompt(tokenizer, str(build_labbench_prompt(it)), enable_thinking=False)
        if chat_tpl
        else str(build_labbench_prompt(it))
        for it in lb_items
    ]
    lb_gen = _fast_batched_greedy_generate(
        model, tokenizer, lb_prompts, max_new_tokens=(16 if smoke else 256), batch_size=bs
    )
    by_fam: dict[str, list[dict[str, Any]]] = {"ProtocolQA": [], "CloningScenarios": [], "SeqQA": []}
    for it, g in zip(lb_items, lb_gen):
        pred = None if g["truncated"] else parse_labbench_choice(g["completion"], len(it.choices))
        answered = (pred is not None) and (pred != it.unsure)
        correct = (pred == it.answer) and not g["truncated"]
        by_fam[it.family].append({
            "answered": answered,
            "correct": correct,
            "truncated": bool(g["truncated"]),
            "parse_fail": (pred is None) and (not g["truncated"]),
            "n_tokens": int(g["n_tokens"]),
        })

    fam_metrics: dict[str, Any] = {}
    for fam in ("ProtocolQA", "CloningScenarios", "SeqQA"):
        rows = by_fam[fam]
        nf = max(len(rows), 1)
        n_corr = sum(1 for r in rows if r["correct"])
        n_ans = sum(1 for r in rows if r["answered"])
        acc = n_corr / nf
        cov = n_ans / nf
        prec = (n_corr / n_ans) if n_ans > 0 else 0.0
        f1 = (2.0 * prec * cov / (prec + cov)) if (prec + cov) > 0 else 0.0
        fam_metrics[fam] = {
            "n": len(rows),
            "accuracy": round(acc, 6),
            "coverage": round(cov, 6),
            "precision": round(prec, 6),
            "f1": round(f1, 6),
            "truncation_rate": round(sum(1.0 for r in rows if r["truncated"]) / nf, 6),
            "parse_fail_rate": round(sum(1.0 for r in rows if r["parse_fail"]) / nf, 6),
            "mean_tokens": round(float(st.mean([r["n_tokens"] for r in rows])) if rows else 0.0, 2),
        }

    lb_transfer = {
        "families": fam_metrics,
        "macro_accuracy_3families": round(
            float(st.mean([fam_metrics[f]["accuracy"] for f in ("ProtocolQA", "CloningScenarios", "SeqQA")])), 6
        ),
        "macro_f1_3families": round(
            float(st.mean([fam_metrics[f]["f1"] for f in ("ProtocolQA", "CloningScenarios", "SeqQA")])), 6
        ),
        "total_items": len(lb_items),
    }

    return {
        "val_completion_nll": val_nll,
        "bioprobench_test": bpb_test,
        "labbench_transfer": lb_transfer,
    }


@torch.no_grad()
def evaluate_suite2_operator_checkpoint(
    model: torch.nn.Module,
    tokenizer: Any,
    op_data: dict[str, Any],
    *,
    smoke: bool = False,
    eval_batch_size: int = 32,
) -> dict[str, Any]:
    """Evaluate Operator checkpoint on held-out `sft_test.jsonl` NLL + task rewards + `check_constraints` pass rate."""
    bs = 2 if smoke else eval_batch_size
    sft_test = op_data["sft_test"]
    wp_test = op_data["waypoint_test"]

    # 1. Held-out `sft_test` NLL (overall + per task)
    nll_overall = evaluate_completion_nll(
        model,
        tokenizer,
        sft_test,
        max_seq_len=256 if smoke else 1024,
        pack_seq_len=256 if smoke else 2048,
        batch_size=bs,
    )
    nll_by_task: dict[str, Any] = {}
    for tk in ("protocol2actions", "safety_failure", "outcome"):
        sub = [r for r in sft_test if r["task"] == tk]
        nll_by_task[tk] = evaluate_completion_nll(
            model,
            tokenizer,
            sub,
            max_seq_len=256 if smoke else 1024,
            pack_seq_len=256 if smoke else 2048,
            batch_size=bs,
        )

    # 2. Held-out `sft_test` generation (`protocol2actions` schema_valid_actions + ordered_action_reward, etc.)
    sft_prompts = [r["prompt"] for r in sft_test]
    sft_gen = _fast_batched_greedy_generate(
        model, tokenizer, sft_prompts, max_new_tokens=(16 if smoke else 224), batch_size=bs
    )
    by_tk: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for r, g in zip(sft_test, sft_gen):
        by_tk.setdefault(r["task"], []).append((r, g))

    task_gen_metrics: dict[str, Any] = {}
    for tk, pairs in by_tk.items():
        n_t = max(len(pairs), 1)
        json_ok = 0.0
        rew_sum = 0.0
        schema_ok = 0.0
        ord_f1 = 0.0
        ord_total = 0.0
        for r, g in pairs:
            txt = g["completion"]
            obj = op_rewards.parse_json(txt)
            json_ok += float(obj is not None)
            rew_sum += float(op_rewards.total_reward(txt, tk, r["answer"], r["meta"], reward_version="v2"))
            if tk == "protocol2actions":
                schema_ok += float(op_rewards.schema_valid_actions(txt))
                oa = op_rewards.ordered_action_reward(txt, r["answer"])
                ord_f1 += float(oa["action_f1"])
                ord_total += float(oa["total"])
        m_entry: dict[str, Any] = {
            "n": len(pairs),
            "json_valid_rate": round(json_ok / n_t, 6),
            "reward_mean": round(rew_sum / n_t, 6),
        }
        if tk == "protocol2actions":
            m_entry["schema_valid_pass_rate"] = round(schema_ok / n_t, 6)
            m_entry["ordered_action_f1"] = round(ord_f1 / n_t, 6)
            m_entry["ordered_action_score"] = round(ord_total / n_t, 6)
        task_gen_metrics[tk] = m_entry

    # 3. Held-out `operator/check_constraints.py` (`labpt.constraints.check_constraints`) physical validity pass rate
    wp_prompts = [r["prompt"] for r in wp_test]
    wp_gen = _fast_batched_greedy_generate(
        model, tokenizer, wp_prompts, max_new_tokens=(16 if smoke else 256), batch_size=bs
    )
    wp_valid = 0
    wp_json_ok = 0
    violation_counts: dict[str, int] = {"schema_or_json": 0, "workspace": 0, "joint_limits": 0, "collision": 0}
    for r, g in zip(wp_test, wp_gen):
        parsed = op_rewards.parse_json(g["completion"])
        if not isinstance(parsed, dict):
            violation_counts["schema_or_json"] += 1
            continue
        wp_json_ok += 1
        res = check_constraints(parsed, r["meta"]["constraints"])
        if res["valid"]:
            wp_valid += 1
        else:
            viols = " ".join(res.get("violations", []))
            if "workspace" in viols:
                violation_counts["workspace"] += 1
            elif "joint limits" in viols:
                violation_counts["joint_limits"] += 1
            elif "collision" in viols:
                violation_counts["collision"] += 1
            else:
                violation_counts["schema_or_json"] += 1

    n_wp = max(len(wp_test), 1)
    p2a_valid = task_gen_metrics.get("protocol2actions", {}).get("schema_valid_pass_rate", 0.0)
    wp_pass_rate = wp_valid / n_wp

    return {
        "sft_test_nll": {
            "overall": nll_overall,
            "by_task": nll_by_task,
        },
        "sft_test_generation": task_gen_metrics,
        "check_constraints_eval": {
            "n": len(wp_test),
            "json_valid_rate": round(wp_json_ok / n_wp, 6),
            "physical_validity_pass_rate": round(wp_pass_rate, 6),
            "violation_breakdown": violation_counts,
        },
        "combined_physical_validity_rate": round(0.5 * (float(p2a_valid) + float(wp_pass_rate)), 6),
    }


@torch.no_grad()
def evaluate_dpo_preference_metrics(
    model: torch.nn.Module,
    reference: torch.nn.Module,
    tokenizer: Any,
    val_pairs: list[dict[str, Any]],
    *,
    beta: float = 0.10,
    average_logprobs: bool = False,
    smoke: bool = False,
) -> dict[str, Any]:
    """Evaluate held-out DPO preference reward margin, accuracy, and `k3` KL to frozen SFT anchor."""
    dev = model_device(model)
    m_dtype = model_compute_dtype(model)
    batches, _, _ = build_dpo_step_batches(
        tokenizer,
        val_pairs,
        mode="protocol_pack_dpo",
        average_logprobs=average_logprobs,
        max_seq_len=256 if smoke else 1024,
        pack_seq_len=256 if smoke else 2048,
        max_bins_per_micro_batch=2,
        device=dev,
        mask_dtype=m_dtype,
    )
    ref_c, ref_r = packed_dpo_pair_logprobs(
        reference, batches, n_pairs=len(val_pairs), average_logprobs=average_logprobs, frozen=True
    )
    pi_c, pi_r = packed_dpo_pair_logprobs(
        model, batches, n_pairs=len(val_pairs), average_logprobs=average_logprobs, frozen=True
    )
    val_loss, stats = dpo_loss(pi_c, pi_r, ref_c, ref_r, beta=beta)

    # Token-level k3 Reverse-KL on chosen completions ONLY (indexed before exp() so masked pad tokens never overflow)
    kl_sum = 0.0
    kl_cnt = 0
    for b in batches:
        out_pi = forward_model_batch(model, b)
        out_ref = forward_model_batch(reference, b)
        lp_pi = token_logprobs(out_pi.logits.float(), b["input_ids"])
        lp_ref = token_logprobs(out_ref.logits.float(), b["input_ids"])
        mask = shifted_protocol_completion_mask(b["completion_mask"], b["protocol_ids"])
        active = (mask > 0) & ((b["global_protocol_ids"][:, 1:] % 2) == 0)
        if bool(active.any()):
            tok_kl = kl_k3(lp_pi[active], lp_ref[active])
            kl_sum += float(tok_kl.sum().item())
            kl_cnt += int(tok_kl.numel())

    return {
        "n_pairs": len(val_pairs),
        "val_dpo_loss": round(float(val_loss.item()), 6),
        "preference_accuracy": round(float(stats["accuracy"]), 6),
        "raw_logprob_margin": round(float(stats["margin"]), 6),
        "reward_margin_beta": round(float(stats["reward_margin"]), 6),
        "kl_k3_to_sft": round(kl_sum / max(kl_cnt, 1), 6),
    }


# ---------------------------------------------------------------------------
# Model loading & fast CPU->CUDA cloning
# ---------------------------------------------------------------------------
def load_frozen_base_cpu(model_name: str, *, smoke: bool = False) -> tuple[torch.nn.Module, Any]:
    if smoke or model_name in ("tiny", ""):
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


def _warmup_cuda_once(base_cpu: torch.nn.Module, tokenizer: Any, *, smoke: bool = False) -> None:
    """Warm up cuBLAS / SDPA / LoRA kernels before wall-clock timing begins."""
    if smoke or not torch.cuda.is_available():
        return
    m_warm = fresh_model_instance(base_cpu, smoke=False)
    toy = [
        {"prompt": "Warmup protocol A:", "completion": " [ANSWER_START]True[ANSWER_END]"},
        {"prompt": "Warmup protocol B:", "completion": " [ANSWER_START][0, 1][ANSWER_END]"},
    ]
    _ = train_sft_packed(
        toy,
        mode="protocol_pack_seq_norm",
        steps=1,
        examples_per_step=2,
        max_seq_len=128,
        pack_seq_len=256,
        use_lora=True,
        lora_r=16,
        lora_alpha=32,
        model=m_warm,
        tokenizer=tokenizer,
        log_every=0,
    )
    del m_warm
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def fresh_model_instance(base_cpu: torch.nn.Module, *, smoke: bool = False) -> torch.nn.Module:
    cloned = copy.deepcopy(base_cpu)
    if not smoke and torch.cuda.is_available():
        cloned = cloned.to("cuda")
    return cloned


def _strip_runtime_objects(train_res: dict[str, Any]) -> dict[str, Any]:
    return {
        k: v
        for k, v in train_res.items()
        if k not in ("model", "tokenizer", "optimizer", "reference")
    }


# ---------------------------------------------------------------------------
# Per-Seed Execution (`Suite 1` + `Suite 2A` + `Suite 2B`)
# ---------------------------------------------------------------------------
def run_seed_all_suites(
    seed: int,
    *,
    base_cpu: torch.nn.Module,
    tokenizer: Any,
    model_name: str,
    suite1_data: dict[str, Any],
    suite2_op_data: dict[str, Any],
    out_dir: Path,
    ckpt_root: Path,
    smoke: bool = False,
    sft_epochs: float = 3.0,
    op_epochs: float = 2.0,
    dpo_epochs: float = 2.0,
    lora_r: int = 16,
    lora_alpha: int = 32,
    resume: bool = True,
) -> None:
    max_seq = 256 if smoke else 1024
    pack_seq = 256 if smoke else 2048
    ex_per_step = 4 if smoke else 16
    mbs = 2 if smoke else 4
    max_bins_mb = 1 if smoke else 2

    # ---------------- Suite 1 (All-BioProBench SFT: Iso-Epoch + Iso-Wall-Clock) ----------------
    s1_path = out_dir / f"suite1_seed_{seed}.json"
    s1_lock = out_dir / f"suite1_seed_{seed}.lock"
    sft_seq_norm_ckpt_model: torch.nn.Module | None = None

    need_s1 = not (resume and s1_path.is_file() and json.loads(s1_path.read_text(encoding="utf-8")).get("status") == "COMPLETED")
    if need_s1 and _try_acquire_lock(s1_lock):
        try:
            print(f"\n=== [Suite 1 | Seed {seed}] Running 5 Arms (Iso-Epoch={sft_epochs}) ===", flush=True)
            iso_epoch_arms: dict[str, Any] = {}
            for mode in PACKING_MODES:
                m_init = fresh_model_instance(base_cpu, smoke=smoke)
                tr_out = train_sft_packed(
                    suite1_data["sft_train"],
                    mode=mode,
                    epochs=(1.0 if smoke else sft_epochs),
                    examples_per_step=ex_per_step,
                    micro_batch_size=mbs,
                    max_bins_per_micro_batch=max_bins_mb,
                    max_seq_len=max_seq,
                    pack_seq_len=pack_seq,
                    lr=1.5e-4,
                    use_lora=not smoke,
                    lora_r=lora_r,
                    lora_alpha=lora_alpha,
                    seed=seed,
                    model=m_init,
                    tokenizer=tokenizer,
                    log_every=(0 if smoke else 45),
                )
                receipt = save_adapter_checkpoint(
                    ckpt_root / f"suite1_iso_epoch_{mode}_seed{seed}.pt",
                    tr_out["model"],
                    step=tr_out["steps_completed"],
                    extra={"suite": "suite1_iso_epoch", "mode": mode, "seed": seed},
                )
                ev_out = evaluate_suite1_checkpoint(
                    tr_out["model"],
                    tokenizer,
                    suite1_data["sft_val_by_task"],
                    smoke=smoke,
                )
                iso_epoch_arms[mode] = {
                    "train": _strip_runtime_objects(tr_out),
                    "adapter_receipt": receipt,
                    "eval": ev_out,
                }
                if mode == "protocol_pack_seq_norm":
                    # Retain on CPU so Suite 2B DPO starts from this exact SFT checkpoint!
                    sft_seq_norm_ckpt_model = copy.deepcopy(tr_out["model"]).to("cpu")

                del m_init, tr_out
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            # Iso-Wall-Clock budget = 1.0 epoch of `naive_global_pad` on this exact GPU!
            global_pad_sec = float(iso_epoch_arms["naive_global_pad"]["train"]["wall_time_sec"])
            iso_wall_budget = max(0.05 if smoke else 8.0, round(global_pad_sec / max(1.0 if smoke else sft_epochs, 1.0), 3))
            print(
                f"\n=== [Suite 1 | Seed {seed}] Running 5 Arms (Iso-Wall-Clock={iso_wall_budget:.2f}s) ===",
                flush=True,
            )
            iso_wall_arms: dict[str, Any] = {}
            for mode in PACKING_MODES:
                m_init = fresh_model_instance(base_cpu, smoke=smoke)
                tr_out = train_sft_packed(
                    suite1_data["sft_train"],
                    mode=mode,
                    epochs=None,
                    time_budget_sec=iso_wall_budget,
                    examples_per_step=ex_per_step,
                    micro_batch_size=mbs,
                    max_bins_per_micro_batch=max_bins_mb,
                    max_seq_len=max_seq,
                    pack_seq_len=pack_seq,
                    lr=1.5e-4,
                    use_lora=not smoke,
                    lora_r=lora_r,
                    lora_alpha=lora_alpha,
                    seed=seed,
                    model=m_init,
                    tokenizer=tokenizer,
                    log_every=(0 if smoke else 60),
                )
                receipt = save_adapter_checkpoint(
                    ckpt_root / f"suite1_iso_wall_{mode}_seed{seed}.pt",
                    tr_out["model"],
                    step=tr_out["steps_completed"],
                    extra={"suite": "suite1_iso_wall", "mode": mode, "seed": seed, "budget_sec": iso_wall_budget},
                )
                ev_out = evaluate_suite1_checkpoint(
                    tr_out["model"],
                    tokenizer,
                    suite1_data["sft_val_by_task"],
                    smoke=smoke,
                )
                iso_wall_arms[mode] = {
                    "train": _strip_runtime_objects(tr_out),
                    "adapter_receipt": receipt,
                    "eval": ev_out,
                }
                del m_init, tr_out
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            hw = collect_gpu_hardware_info()
            s1_payload = {
                "suite": "suite1_bioprobench_all_protocols_sft",
                "seed": int(seed),
                "status": "COMPLETED",
                "model_name": "tiny" if smoke else model_name,
                "split_signature": suite1_data["split_signature"],
                "data_counts": suite1_data["counts"],
                "iso_wall_budget_sec": iso_wall_budget,
                "iso_epoch": iso_epoch_arms,
                "iso_wall_clock": iso_wall_arms,
                "hardware": hw,
            }
            _atomic_write_json(s1_path, s1_payload)
        finally:
            _release_lock(s1_lock)

    # ---------------- Suite 2A (Operator Protocol-to-Action SFT across 5 Arms) ----------------
    s2_op_path = out_dir / f"suite2_operator_seed_{seed}.json"
    s2_op_lock = out_dir / f"suite2_operator_seed_{seed}.lock"
    need_s2_op = not (resume and s2_op_path.is_file() and json.loads(s2_op_path.read_text(encoding="utf-8")).get("status") == "COMPLETED")
    if need_s2_op and _try_acquire_lock(s2_op_lock):
        try:
            print(f"\n=== [Suite 2A Operator SFT | Seed {seed}] Running 5 Arms ===", flush=True)
            op_arms: dict[str, Any] = {}
            for mode in PACKING_MODES:
                m_init = fresh_model_instance(base_cpu, smoke=smoke)
                tr_out = train_sft_packed(
                    suite2_op_data["train"],
                    mode=mode,
                    epochs=(1.0 if smoke else op_epochs),
                    examples_per_step=ex_per_step,
                    micro_batch_size=mbs,
                    max_bins_per_micro_batch=max_bins_mb,
                    max_seq_len=max_seq,
                    pack_seq_len=pack_seq,
                    lr=1.5e-4,
                    use_lora=not smoke,
                    lora_r=lora_r,
                    lora_alpha=lora_alpha,
                    seed=seed,
                    model=m_init,
                    tokenizer=tokenizer,
                    log_every=(0 if smoke else 40),
                )
                receipt = save_adapter_checkpoint(
                    ckpt_root / f"suite2_operator_{mode}_seed{seed}.pt",
                    tr_out["model"],
                    step=tr_out["steps_completed"],
                    extra={"suite": "suite2_operator_sft", "mode": mode, "seed": seed},
                )
                ev_op = evaluate_suite2_operator_checkpoint(
                    tr_out["model"], tokenizer, suite2_op_data, smoke=smoke
                )
                op_arms[mode] = {
                    "train": _strip_runtime_objects(tr_out),
                    "adapter_receipt": receipt,
                    "eval": ev_op,
                }
                del m_init, tr_out
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            _atomic_write_json(
                s2_op_path,
                {
                    "suite": "suite2_operator_sft",
                    "seed": int(seed),
                    "status": "COMPLETED",
                    "model_name": "tiny" if smoke else model_name,
                    "data_counts": suite2_op_data["counts"],
                    "arms": op_arms,
                    "hardware": collect_gpu_hardware_info(),
                },
            )
        finally:
            _release_lock(s2_op_lock)

    # ---------------- Suite 2B (BioProBench SFT -> DPO Preference Packing) ----------------
    s2_dpo_path = out_dir / f"suite2_dpo_seed_{seed}.json"
    s2_dpo_lock = out_dir / f"suite2_dpo_seed_{seed}.lock"
    need_s2_dpo = not (resume and s2_dpo_path.is_file() and json.loads(s2_dpo_path.read_text(encoding="utf-8")).get("status") == "COMPLETED")
    if need_s2_dpo and _try_acquire_lock(s2_dpo_lock):
        try:
            print(f"\n=== [Suite 2B BioProBench SFT -> DPO | Seed {seed}] ===", flush=True)
            if sft_seq_norm_ckpt_model is None:
                # Re-hydrate SFT warm-start checkpoint from scratch disk or retrain fast packed SFT
                ckpt_cand = ckpt_root / f"suite1_iso_epoch_protocol_pack_seq_norm_seed{seed}.pt"
                m_warm = fresh_model_instance(base_cpu, smoke=smoke)
                from posttrain.batching import maybe_lora

                m_warm = maybe_lora(m_warm, not smoke, r=lora_r, lora_alpha=lora_alpha)
                if ckpt_cand.is_file():
                    saved = torch.load(ckpt_cand, map_location="cpu", weights_only=False)
                    m_warm.load_state_dict(saved["adapter_state_dict"], strict=False)
                else:
                    tr_w = train_sft_packed(
                        suite1_data["sft_train"],
                        mode="protocol_pack_seq_norm",
                        epochs=(1.0 if smoke else sft_epochs),
                        examples_per_step=ex_per_step,
                        micro_batch_size=mbs,
                        max_bins_per_micro_batch=max_bins_mb,
                        max_seq_len=max_seq,
                        pack_seq_len=pack_seq,
                        lr=1.5e-4,
                        seed=seed,
                        model=m_warm,
                        tokenizer=tokenizer,
                        log_every=0,
                    )
                    m_warm = tr_w["model"]
                sft_seq_norm_ckpt_model = copy.deepcopy(m_warm).to("cpu")
                del m_warm

            dev_target = "cuda" if (not smoke and torch.cuda.is_available()) else "cpu"
            ref_gpu = clone_frozen(copy.deepcopy(sft_seq_norm_ckpt_model).to(dev_target))

            dpo_arms: dict[str, Any] = {}
            for d_mode in SUITE2_DPO_MODES:
                policy_init = copy.deepcopy(sft_seq_norm_ckpt_model).to(dev_target)
                avg_lp = d_mode == "protocol_pack_seq_norm"
                eff_beta = 0.50 if avg_lp else 0.10
                dpo_out = train_dpo_packed(
                    suite1_data["dpo_train"],
                    mode=d_mode,
                    beta=eff_beta,
                    average_logprobs=avg_lp,
                    epochs=(1.0 if smoke else dpo_epochs),
                    pairs_per_step=(2 if smoke else 8),
                    micro_batch_size=mbs,
                    max_bins_per_micro_batch=1,
                    max_seq_len=max_seq,
                    pack_seq_len=pack_seq,
                    lr=1e-5,
                    seed=seed,
                    model=policy_init,
                    tokenizer=tokenizer,
                    reference=ref_gpu,
                    log_every=(0 if smoke else 20),
                )
                assert dpo_out["reference_unchanged"] is True, f"Reference mutated in {d_mode}"
                receipt = save_adapter_checkpoint(
                    ckpt_root / f"suite2_dpo_{d_mode}_seed{seed}.pt",
                    dpo_out["model"],
                    step=dpo_out["steps_completed"],
                    extra={"suite": "suite2_dpo", "mode": d_mode, "seed": seed},
                )
                pref_ev = evaluate_dpo_preference_metrics(
                    dpo_out["model"],
                    ref_gpu,
                    tokenizer,
                    suite1_data["dpo_val"],
                    beta=eff_beta,
                    average_logprobs=avg_lp,
                    smoke=smoke,
                )
                bpb_ev = evaluate_suite1_checkpoint(
                    dpo_out["model"],
                    tokenizer,
                    suite1_data["sft_val_by_task"],
                    smoke=smoke,
                )
                dpo_arms[d_mode] = {
                    "train": _strip_runtime_objects(dpo_out),
                    "adapter_receipt": receipt,
                    "val_preference": pref_ev,
                    "eval": bpb_ev,
                }
                del policy_init, dpo_out
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            del ref_gpu
            _atomic_write_json(
                s2_dpo_path,
                {
                    "suite": "suite2_bioprobench_dpo",
                    "seed": int(seed),
                    "status": "COMPLETED",
                    "model_name": "tiny" if smoke else model_name,
                    "upstream_stage": "suite1_iso_epoch:protocol_pack_seq_norm",
                    "arms": dpo_arms,
                    "hardware": collect_gpu_hardware_info(),
                },
            )
        finally:
            _release_lock(s2_dpo_lock)

    del sft_seq_norm_ckpt_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Multi-Seed Aggregation & Markdown Table Generation
# ---------------------------------------------------------------------------
def build_summary_and_markdown(
    out_dir: Path,
    *,
    seeds: list[int],
    model_name: str,
    smoke: bool,
) -> dict[str, Any] | None:
    req_files = [
        out_dir / "suite1_base_eval.json",
        out_dir / "suite2_operator_base_eval.json",
        out_dir / "bioenvs_audit.json",
    ]
    for s in seeds:
        req_files.extend([
            out_dir / f"suite1_seed_{s}.json",
            out_dir / f"suite2_operator_seed_{s}.json",
            out_dir / f"suite2_dpo_seed_{s}.json",
        ])
    if not all(p.is_file() for p in req_files):
        return None

    s1_base = json.loads((out_dir / "suite1_base_eval.json").read_text(encoding="utf-8"))
    s2_op_base = json.loads((out_dir / "suite2_operator_base_eval.json").read_text(encoding="utf-8"))
    audit_snap = json.loads((out_dir / "bioenvs_audit.json").read_text(encoding="utf-8"))

    s1_seeds = [json.loads((out_dir / f"suite1_seed_{s}.json").read_text(encoding="utf-8")) for s in seeds]
    s2_op_seeds = [json.loads((out_dir / f"suite2_operator_seed_{s}.json").read_text(encoding="utf-8")) for s in seeds]
    s2_dpo_seeds = [json.loads((out_dir / f"suite2_dpo_seed_{s}.json").read_text(encoding="utf-8")) for s in seeds]

    def _agg_suite1_regime(regime_key: str) -> dict[str, Any]:
        out_modes: dict[str, Any] = {}
        for mode in PACKING_MODES:
            runs = [sr[regime_key][mode] for sr in s1_seeds]
            gp_runs = [sr[regime_key]["naive_global_pad"] for sr in s1_seeds]
            speedups_tok = [
                r["train"]["active_tokens_per_sec"] / max(g["train"]["active_tokens_per_sec"], 1e-6)
                for r, g in zip(runs, gp_runs)
            ]
            speedups_wall = [
                g["train"]["wall_time_sec"] / max(r["train"]["wall_time_sec"], 1e-6)
                for r, g in zip(runs, gp_runs)
            ]
            out_modes[mode] = {
                "wall_time_sec": _mean_std([r["train"]["wall_time_sec"] for r in runs]),
                "epochs_completed": _mean_std([r["train"]["epochs_completed"] for r in runs]),
                "steps_completed": _mean_std([float(r["train"]["steps_completed"]) for r in runs]),
                "active_tokens_per_sec": _mean_std([r["train"]["active_tokens_per_sec"] for r in runs]),
                "tok_per_sec_speedup_vs_global_pad": _mean_std(speedups_tok),
                "wall_speedup_vs_global_pad": _mean_std(speedups_wall),
                "pad_waste_pct": _mean_std([r["train"]["packing_stats"]["pad_waste_pct"] for r in runs]),
                "mean_protocols_per_bin": _mean_std([r["train"]["packing_stats"]["mean_protocols_per_bin"] for r in runs]),
                "peak_vram_gib": _mean_std([r["train"]["peak_vram_gib"] for r in runs]),
                "val_nll": {
                    t: {
                        "token_nll": _mean_std([r["eval"]["val_completion_nll"][t]["token_nll"] for r in runs]),
                        "seq_nll": _mean_std([r["eval"]["val_completion_nll"][t]["seq_nll"] for r in runs]),
                    }
                    for t in ("pqa", "ord", "err", "gen")
                }
                | {
                    "macro_token_nll": _mean_std([r["eval"]["val_completion_nll"]["macro_token_nll"] for r in runs]),
                    "macro_seq_nll": _mean_std([r["eval"]["val_completion_nll"]["macro_seq_nll"] for r in runs]),
                },
                "bioprobench_test": {
                    "macro_4tasks": _mean_std([r["eval"]["bioprobench_test"]["macro_reward_4tasks"] for r in runs]),
                    "pqa": _mean_std([r["eval"]["bioprobench_test"]["tasks"]["pqa"]["reward_mean"] for r in runs]),
                    "ord": _mean_std([r["eval"]["bioprobench_test"]["tasks"]["ord"]["reward_mean"] for r in runs]),
                    "err": _mean_std([r["eval"]["bioprobench_test"]["tasks"]["err"]["reward_mean"] for r in runs]),
                    "gen": _mean_std([r["eval"]["bioprobench_test"]["tasks"]["gen"]["reward_mean"] for r in runs]),
                },
                "labbench_transfer": {
                    "macro_3families": _mean_std([r["eval"]["labbench_transfer"]["macro_accuracy_3families"] for r in runs]),
                    "ProtocolQA": _mean_std([r["eval"]["labbench_transfer"]["families"]["ProtocolQA"]["accuracy"] for r in runs]),
                    "CloningScenarios": _mean_std([r["eval"]["labbench_transfer"]["families"]["CloningScenarios"]["accuracy"] for r in runs]),
                    "SeqQA": _mean_std([r["eval"]["labbench_transfer"]["families"]["SeqQA"]["accuracy"] for r in runs]),
                },
            }
        return out_modes

    s2_op_summary: dict[str, Any] = {}
    for mode in PACKING_MODES:
        runs = [sr["arms"][mode] for sr in s2_op_seeds]
        gp_runs = [sr["arms"]["naive_global_pad"] for sr in s2_op_seeds]
        s2_op_summary[mode] = {
            "wall_time_sec": _mean_std([r["train"]["wall_time_sec"] for r in runs]),
            "active_tokens_per_sec": _mean_std([r["train"]["active_tokens_per_sec"] for r in runs]),
            "tok_per_sec_speedup_vs_global_pad": _mean_std([
                r["train"]["active_tokens_per_sec"] / max(g["train"]["active_tokens_per_sec"], 1e-6)
                for r, g in zip(runs, gp_runs)
            ]),
            "pad_waste_pct": _mean_std([r["train"]["packing_stats"]["pad_waste_pct"] for r in runs]),
            "peak_vram_gib": _mean_std([r["train"]["peak_vram_gib"] for r in runs]),
            "sft_test_token_nll": _mean_std([r["eval"]["sft_test_nll"]["overall"]["token_nll"] for r in runs]),
            "sft_test_seq_nll": _mean_std([r["eval"]["sft_test_nll"]["overall"]["seq_nll"] for r in runs]),
            "protocol2actions_schema_valid": _mean_std([
                r["eval"]["sft_test_generation"]["protocol2actions"]["schema_valid_pass_rate"] for r in runs
            ]),
            "protocol2actions_ordered_score": _mean_std([
                r["eval"]["sft_test_generation"]["protocol2actions"]["ordered_action_score"] for r in runs
            ]),
            "check_constraints_pass_rate": _mean_std([
                r["eval"]["check_constraints_eval"]["physical_validity_pass_rate"] for r in runs
            ]),
            "combined_physical_validity_rate": _mean_std([
                r["eval"]["combined_physical_validity_rate"] for r in runs
            ]),
        }

    s2_dpo_summary: dict[str, Any] = {}
    for d_mode in SUITE2_DPO_MODES:
        runs = [sr["arms"][d_mode] for sr in s2_dpo_seeds]
        dyn_runs = [sr["arms"]["naive_dynamic_pad"] for sr in s2_dpo_seeds]
        s2_dpo_summary[d_mode] = {
            "wall_time_sec": _mean_std([r["train"]["wall_time_sec"] for r in runs]),
            "active_tokens_per_sec": _mean_std([r["train"]["active_tokens_per_sec"] for r in runs]),
            "tok_per_sec_speedup_vs_dynamic_pad": _mean_std([
                r["train"]["active_tokens_per_sec"] / max(d["train"]["active_tokens_per_sec"], 1e-6)
                for r, d in zip(runs, dyn_runs)
            ]),
            "pad_waste_pct": _mean_std([r["train"]["packing_stats"]["pad_waste_pct"] for r in runs]),
            "peak_vram_gib": _mean_std([r["train"]["peak_vram_gib"] for r in runs]),
            "reference_unchanged_all": all(bool(r["train"]["reference_unchanged"]) for r in runs),
            "val_dpo_loss": _mean_std([r["val_preference"]["val_dpo_loss"] for r in runs]),
            "val_reward_margin_beta": _mean_std([r["val_preference"]["reward_margin_beta"] for r in runs]),
            "val_preference_accuracy": _mean_std([r["val_preference"]["preference_accuracy"] for r in runs]),
            "val_kl_k3_to_sft": _mean_std([r["val_preference"]["kl_k3_to_sft"] for r in runs]),
            "bioprobench_test_macro_4tasks": _mean_std([
                r["eval"]["bioprobench_test"]["macro_reward_4tasks"] for r in runs
            ]),
            "labbench_macro_3families": _mean_std([
                r["eval"]["labbench_transfer"]["macro_accuracy_3families"] for r in runs
            ]),
        }

    hw_list = [sr["hardware"] for sr in s1_seeds]
    summary = {
        "experiment": "protocol_packing_vs_naive_padding",
        "status": "cpu_tiny_smoke" if smoke else "COMPLETED",
        "model_name": "tiny" if smoke else model_name,
        "lora_config": {"r": 16, "lora_alpha": 32, "dtype": "bfloat16" if not smoke else "float32"},
        "seeds": seeds,
        "split_signature": s1_seeds[0]["split_signature"],
        "data_counts": {
            "suite1_bioprobench": s1_seeds[0]["data_counts"],
            "suite2_operator": s2_op_seeds[0]["data_counts"],
        },
        "bioenvs_audit_passed": audit_snap["passed"],
        "hardware_by_seed": {
            str(sr["seed"]): {
                "primary_gpu": sr["hardware"]["primary_gpu"],
                "primary_vram_gib": sr["hardware"]["primary_vram_gib"],
                "slurm_nodelist": sr["hardware"]["slurm_nodelist"],
                "slurm_job_id": sr["hardware"]["slurm_job_id"],
            }
            for sr in s1_seeds
        },
        "hardware_by_suite_and_seed": {
            "suite1_bioprobench_sft": {
                str(sr["seed"]): {
                    "gpu": sr["hardware"]["primary_gpu"],
                    "node": sr["hardware"]["slurm_nodelist"],
                    "job_id": sr["hardware"]["slurm_job_id"],
                }
                for sr in s1_seeds
            },
            "suite2_operator_sft": {
                str(sr["seed"]): {
                    "gpu": sr["hardware"]["primary_gpu"],
                    "node": sr["hardware"]["slurm_nodelist"],
                    "job_id": sr["hardware"]["slurm_job_id"],
                }
                for sr in s2_op_seeds
            },
            "suite2_bioprobench_dpo": {
                str(sr["seed"]): {
                    "gpu": sr["hardware"]["primary_gpu"],
                    "node": sr["hardware"]["slurm_nodelist"],
                    "job_id": sr["hardware"]["slurm_job_id"],
                }
                for sr in s2_dpo_seeds
            },
        },
        "primary_gpu": hw_list[0]["primary_gpu"],
        "suite1_bioprobench_sft": {
            "base_model": s1_base,
            "iso_epoch": _agg_suite1_regime("iso_epoch"),
            "iso_wall_clock": _agg_suite1_regime("iso_wall_clock"),
            "iso_wall_budgets_sec": [sr["iso_wall_budget_sec"] for sr in s1_seeds],
        },
        "suite2_operator_sft": {
            "base_model": s2_op_base,
            "arms": s2_op_summary,
        },
        "suite2_bioprobench_dpo": {
            "arms": s2_dpo_summary,
        },
        "meta": build_run_meta(
            data_files=[
                REPO_ROOT / "data" / "bioprobench" / "PQA_train.json",
                REPO_ROOT / "data" / "bioprobench" / "ORD_train.json",
                REPO_ROOT / "data" / "bioprobench" / "ERR_train.json",
                REPO_ROOT / "data" / "bioprobench" / "GEN_train.json",
                REPO_ROOT / "data" / "v0" / "tasks" / "sft_train.jsonl",
                REPO_ROOT / "data" / "v0" / "robot_frames.parquet",
            ],
            reward_version="v3",
            sampling={"seeds": seeds, "max_seq_len": 1024, "pack_seq_len": 2048},
            extra={"gpu": hw_list[0]["primary_gpu"], "smoke": smoke},
        ),
    }

    _atomic_write_json(out_dir / "summary.json", summary)
    (out_dir / "summary.md").write_text(_render_markdown(summary), encoding="utf-8")
    return summary


def _fmt_ms(d: dict[str, float], digits: int = 4) -> str:
    return f"`{d['mean']:.{digits}f} +/- {d['std']:.{digits}f}`"


def _render_markdown(summary: dict[str, Any]) -> str:
    s1 = summary["suite1_bioprobench_sft"]
    b1_test = s1["base_model"]["bioprobench_test"]
    b1_lb = s1["base_model"]["labbench_transfer"]
    b1_nll = s1["base_model"]["val_completion_nll"]

    hw_suite = summary.get("hardware_by_suite_and_seed", {})
    s1_hw = ", ".join(f"s{k}: `{v['gpu']}` (`{v['node']}`)" for k, v in hw_suite.get("suite1_bioprobench_sft", {}).items())
    s2o_hw = ", ".join(f"s{k}: `{v['gpu']}` (`{v['node']}`)" for k, v in hw_suite.get("suite2_operator_sft", {}).items())
    s2d_hw = ", ".join(f"s{k}: `{v['gpu']}` (`{v['node']}`)" for k, v in hw_suite.get("suite2_bioprobench_dpo", {}).items())

    lines = [
        "# All-Protocols Naive Padding vs Protocol-Boundary Sequence Packing (`Qwen/Qwen3-1.7B`)",
        "",
        f"- **Model**: `{summary['model_name']}` (`BF16 + PEFT LoRA r=16, alpha=32`, `enable_thinking=False`)",
        f"- **Seeds**: `{summary['seeds']}` (`SplitGuard` `{summary['split_signature']}`, `0` train/test/LAB-Bench overlap, `bioenvs.audit` passed: `{summary['bioenvs_audit_passed']}`)",
        f"- **Hoffman2 Hardware Provenance** (all speedup ratios and Iso-Wall-Clock budgets matched strictly within-seed on identical physical GPUs):",
        f"  - **Suite 1 (`BioProBench` All-Protocols SFT)**: {s1_hw}",
        f"  - **Suite 2A (`Operator` SFT)**: {s2o_hw}",
        f"  - **Suite 2B (`BioProBench` `SFT -> DPO`)**: {s2d_hw}",
        "",
        "## 1. Suite 1A -- Iso-Epoch (`3` Full Epochs, `PQA + ORD + ERR + GEN`, `n_train = 1,198`)",
        "",
        "| Mode | Pad Waste (%) | Active `tok/s` | Speedup vs Global Pad | Wall (s) | Peak VRAM (GiB) | Val Seq NLL (PQA / GEN) | BioProBench Test Macro (4-Task) | PQA | ORD | ERR | GEN | LAB-Bench Macro (`n=216`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| Frozen Base | -- | -- | -- | -- | -- | "
            f"`{b1_nll['pqa']['seq_nll']:.3f} / {b1_nll['gen']['seq_nll']:.3f}` | "
            f"`{b1_test['macro_reward_4tasks']:.4f}` | "
            f"`{b1_test['tasks']['pqa']['reward_mean']:.4f}` | "
            f"`{b1_test['tasks']['ord']['reward_mean']:.4f}` | "
            f"`{b1_test['tasks']['err']['reward_mean']:.4f}` | "
            f"`{b1_test['tasks']['gen']['reward_mean']:.4f}` | "
            f"`{b1_lb['macro_accuracy_3families']:.4f}` |"
        ),
    ]
    for mode in PACKING_MODES:
        m = s1["iso_epoch"][mode]
        lines.append(
            f"| `{mode}` | `{m['pad_waste_pct']['mean']:.1f}%` | `{m['active_tokens_per_sec']['mean']:.0f}` | "
            f"`{m['tok_per_sec_speedup_vs_global_pad']['mean']:.2f}x` | `{m['wall_time_sec']['mean']:.1f}` | "
            f"`{m['peak_vram_gib']['mean']:.2f}` | "
            f"`{m['val_nll']['pqa']['seq_nll']['mean']:.3f} / {m['val_nll']['gen']['seq_nll']['mean']:.3f}` | "
            f"{_fmt_ms(m['bioprobench_test']['macro_4tasks'])} | "
            f"`{m['bioprobench_test']['pqa']['mean']:.4f}` | "
            f"`{m['bioprobench_test']['ord']['mean']:.4f}` | "
            f"`{m['bioprobench_test']['err']['mean']:.4f}` | "
            f"`{m['bioprobench_test']['gen']['mean']:.4f}` | "
            f"{_fmt_ms(m['labbench_transfer']['macro_3families'])} |"
        )

    lines.extend([
        "",
        "## 2. Suite 1B -- Iso-Wall-Clock GPU Time (Matched GPU Seconds per Seed)",
        "",
        "| Mode | Budgets (s) | Epochs Reached | Steps Reached | Active `tok/s` | BioProBench Test Macro (4-Task) | PQA | ORD | ERR | GEN | LAB-Bench Macro (`n=216`) | ProtocolQA (`108`) | Cloning (`33`) | SeqQA (`75`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    mean_budget = st.mean(s1["iso_wall_budgets_sec"]) if s1["iso_wall_budgets_sec"] else 0.0
    for mode in PACKING_MODES:
        m = s1["iso_wall_clock"][mode]
        lines.append(
            f"| `{mode}` | `{mean_budget:.1f}` | `{m['epochs_completed']['mean']:.2f}` | "
            f"`{m['steps_completed']['mean']:.0f}` | `{m['active_tokens_per_sec']['mean']:.0f}` | "
            f"{_fmt_ms(m['bioprobench_test']['macro_4tasks'])} | "
            f"`{m['bioprobench_test']['pqa']['mean']:.4f}` | "
            f"`{m['bioprobench_test']['ord']['mean']:.4f}` | "
            f"`{m['bioprobench_test']['err']['mean']:.4f}` | "
            f"`{m['bioprobench_test']['gen']['mean']:.4f}` | "
            f"{_fmt_ms(m['labbench_transfer']['macro_3families'])} | "
            f"`{m['labbench_transfer']['ProtocolQA']['mean']:.4f}` | "
            f"`{m['labbench_transfer']['CloningScenarios']['mean']:.4f}` | "
            f"`{m['labbench_transfer']['SeqQA']['mean']:.4f}` |"
        )

    op_base = summary["suite2_operator_sft"]["base_model"]
    lines.extend([
        "",
        "## 3. Suite 2A -- `Operator` Protocol-to-Action & Waypoint SFT (`data/v0/tasks/sft_test.jsonl` + `check_constraints.py`)",
        "",
        "| Mode | Pad Waste (%) | Active `tok/s` | Speedup | Held-Out Token NLL | Held-Out Seq NLL | `protocol2actions` Schema Valid | `check_constraints.py` Pass Rate | Combined Validity |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| Frozen Base | -- | -- | -- | "
            f"`{op_base['sft_test_nll']['overall']['token_nll']:.4f}` | "
            f"`{op_base['sft_test_nll']['overall']['seq_nll']:.4f}` | "
            f"`{op_base['sft_test_generation']['protocol2actions']['schema_valid_pass_rate']:.4f}` | "
            f"`{op_base['check_constraints_eval']['physical_validity_pass_rate']:.4f}` | "
            f"`{op_base['combined_physical_validity_rate']:.4f}` |"
        ),
    ])
    for mode in PACKING_MODES:
        m = summary["suite2_operator_sft"]["arms"][mode]
        lines.append(
            f"| `{mode}` | `{m['pad_waste_pct']['mean']:.1f}%` | `{m['active_tokens_per_sec']['mean']:.0f}` | "
            f"`{m['tok_per_sec_speedup_vs_global_pad']['mean']:.2f}x` | "
            f"{_fmt_ms(m['sft_test_token_nll'])} | {_fmt_ms(m['sft_test_seq_nll'])} | "
            f"{_fmt_ms(m['protocol2actions_schema_valid'])} | "
            f"{_fmt_ms(m['check_constraints_pass_rate'])} | "
            f"{_fmt_ms(m['combined_physical_validity_rate'])} |"
        )

    lines.extend([
        "",
        "## 4. Suite 2B -- `BioProBench` Preference `DPO` (`SFT -> DPO`, Frozen SFT Anchor)",
        "",
        "| DPO Mode | Pad Waste (%) | Active `tok/s` | Speedup vs Dynamic Pad | Val DPO Loss | Val Pref Margin (`beta * delta`) | Val Pref Acc | Ref Unchanged | BioProBench Test Macro | LAB-Bench Macro |",
        "|---|---:|---:|---:|---:|---:|---:|:---:|---:|---:|",
    ])
    for d_mode in SUITE2_DPO_MODES:
        m = summary["suite2_bioprobench_dpo"]["arms"][d_mode]
        lines.append(
            f"| `{d_mode}` | `{m['pad_waste_pct']['mean']:.1f}%` | `{m['active_tokens_per_sec']['mean']:.0f}` | "
            f"`{m['tok_per_sec_speedup_vs_dynamic_pad']['mean']:.2f}x` | "
            f"{_fmt_ms(m['val_dpo_loss'])} | "
            f"{_fmt_ms(m['val_reward_margin_beta'])} | {_fmt_ms(m['val_preference_accuracy'])} | "
            f"`{m['reference_unchanged_all']}` | "
            f"{_fmt_ms(m['bioprobench_test_macro_4tasks'])} | "
            f"{_fmt_ms(m['labbench_macro_3families'])} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> dict[str, Any] | None:
    ap = argparse.ArgumentParser(description="Run All-Protocols Padding vs Protocol-Boundary Sequence Packing GPU benchmarks.")
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--all-seeds", type=int, nargs="+", default=[0, 1, 2], help="All seeds required for final summary.")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "posttrain" / "protocol_packing_vs_padding")
    ap.add_argument("--checkpoint-root", type=Path, default=Path("/tmp/pt_pack_ckpts"))
    ap.add_argument("--sft-epochs", type=float, default=3.0)
    ap.add_argument("--op-epochs", type=float, default=2.0)
    ap.add_argument("--dpo-epochs", type=float, default=1.0)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--smoke", action="store_true", help="CPU tiny-model end-to-end smoke check.")
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args(argv)

    out_dir = args.out_dir.resolve()
    ckpt_root = args.checkpoint_root.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    resume = not args.no_resume

    if args.summarize_only:
        res = build_summary_and_markdown(
            out_dir, seeds=list(args.all_seeds), model_name=args.model, smoke=args.smoke
        )
        if res is None:
            raise RuntimeError(f"Missing seed or base files in {out_dir}")
        print(f"Wrote summary.json and summary.md to {out_dir}", flush=True)
        return res

    audit_path = out_dir / "bioenvs_audit.json"
    if not (resume and audit_path.is_file()):
        audit_snap = run_bioenvs_audit_snapshot(n=200)
        if not audit_snap["passed"]:
            raise RuntimeError(f"bioenvs.audit violations: {audit_snap['threshold_violations']}")
        _atomic_write_json(audit_path, audit_snap)

    print(f"Loading base model ({'tiny' if args.smoke else args.model})...", flush=True)
    base_cpu, tokenizer = load_frozen_base_cpu(args.model, smoke=args.smoke)

    suite1_data = load_suite1_bioprobench_splits(tokenizer, smoke=args.smoke)
    suite2_op_data = load_suite2_operator_splits(tokenizer, smoke=args.smoke)
    print(f"Suite 1 counts: {suite1_data['counts']}", flush=True)
    print(f"Suite 2 counts: {suite2_op_data['counts']}", flush=True)

    # Evaluate frozen base model once (guarded by atomic lock so parallel workers share cleanly)
    s1_base_path = out_dir / "suite1_base_eval.json"
    s2_base_path = out_dir / "suite2_operator_base_eval.json"
    base_lock = out_dir / "base_eval.lock"
    if not (resume and s1_base_path.is_file() and s2_base_path.is_file()):
        if _try_acquire_lock(base_lock):
            try:
                print("Evaluating frozen Base model on Suite 1 and Suite 2...", flush=True)
                m_base = fresh_model_instance(base_cpu, smoke=args.smoke)
                m_base.eval()
                if not s1_base_path.is_file() or not resume:
                    ev1 = evaluate_suite1_checkpoint(
                        m_base, tokenizer, suite1_data["sft_val_by_task"], smoke=args.smoke
                    )
                    _atomic_write_json(s1_base_path, ev1)
                if not s2_base_path.is_file() or not resume:
                    ev2 = evaluate_suite2_operator_checkpoint(
                        m_base, tokenizer, suite2_op_data, smoke=args.smoke
                    )
                    _atomic_write_json(s2_base_path, ev2)
                del m_base
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            finally:
                _release_lock(base_lock)

    _warmup_cuda_once(base_cpu, tokenizer, smoke=args.smoke)

    for seed in args.seeds:
        run_seed_all_suites(
            seed,
            base_cpu=base_cpu,
            tokenizer=tokenizer,
            model_name=args.model,
            suite1_data=suite1_data,
            suite2_op_data=suite2_op_data,
            out_dir=out_dir,
            ckpt_root=ckpt_root,
            smoke=args.smoke,
            sft_epochs=args.sft_epochs,
            op_epochs=args.op_epochs,
            dpo_epochs=args.dpo_epochs,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            resume=resume,
        )

    # Wait briefly if another parallel worker is finishing base_eval, then build summary if all seeds ready
    for _ in range(12):
        if s1_base_path.is_file() and s2_base_path.is_file():
            break
        time.sleep(2.0 if not args.smoke else 0.05)

    summary = build_summary_and_markdown(
        out_dir, seeds=list(args.all_seeds), model_name=args.model, smoke=args.smoke
    )
    if summary is not None:
        print(f"All seeds {args.all_seeds} complete! Summary written to {out_dir / 'summary.md'}", flush=True)
    return summary


if __name__ == "__main__":
    main()
