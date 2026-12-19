"""Wave 8 Multimodal `[molecules]+[physics]` 4D Protocol-Packed `SFT -> DPO -> GDPO` GPU Runner.

Solves the Wave 6 (`M2`) zero-shot multimodal context accuracy drop (`-10.9 pp` on `Qwen3-8B` and
`-3.1 pp` on `Qwen3-1.7B` on `LAB-Bench ProtocolQA`) by combining Wave 7's zero-leakage 4D
block-diagonal `protocol_pack_seq_norm` (`posttrain/protocol_packing.py`) with:
  1. Deterministic `[molecules]` + `[physics]` perception synthesis (`posttrain/multimodal_context.py`),
  2. Context-Dropout & Distractor-Immunity Curriculum (`50%` Matched / `25%` Distractor / `25%` Plain),
  3. Multimodal Consistency Verifier Reward (`r_mm_phys`) for 4D-Packed DPO & Multi-Reward GDPO.

Controlled 4-Arm x 3-Seed (`[0, 1, 2]`) Experimental Design on `Qwen/Qwen3-1.7B` (BF16 + LoRA `r=16, alpha=32`):
  - Arm 1 (`base_zero_shot`): Pre-trained base policy evaluated under `plain`, `matched`, and
    `distractor` context conditions (reproducing & quantifying the `M2` zero-shot context drop;
    supports optional `--compare-zeroshot-models Qwen/Qwen3-4B Qwen/Qwen3-8B`).
  - Arm 2 (`text_only_packed_sft`): 4D `protocol_pack_seq_norm` SFT trained strictly on plain-text
    `BioProBench` (`PQA+ORD+ERR+GEN`) + `Operator` trajectories, evaluated under `plain`, `matched`,
    and `distractor` context conditions.
  - Arm 3 (`mm_packed_sft`): Identical training examples, budget, and 4D `protocol_pack_seq_norm`
    packing trained with the `50% Matched / 25% Distractor / 25% Plain` curriculum.
  - Arm 4 (`mm_packed_sft_dpo_gdpo`): Full 3-stage `MM-Packed SFT -> 4D-Packed Multimodal DPO ->
    Multimodal Verifier GDPO` (`advantage_mode="gdpo"`, `k3` Reverse-KL anchored to frozen `MM-SFT`).

Strict Evaluation & Contamination Safeguards:
  - Held-out `BioProBench` `test` (`PQA`, `ORD`, `ERR`, `GEN` `v3` verifiers + `r_mm_phys` audit)
    and held-out `LAB-Bench` (`ProtocolQA` `n=108` + `CloningScenarios` `n=33`, `eval_only=True`
    enforced by `LabBenchEvalOnlyGuard` with zero training overlap) across ALL THREE context
    conditions (`plain`, `matched`, `distractor`).
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import logging
import os
import random
import re
import shutil
import socket
import statistics as st
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common.run_meta import build_run_meta  # noqa: E402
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
from posttrain.losses import dpo_loss  # noqa: E402
from posttrain.multimodal_context import (  # noqa: E402
    LabBenchEvalOnlyGuard,
    apply_multimodal_curriculum,
    benchmark_chunked_vs_dense_logprobs,
    build_multimodal_dpo_batches,
    chunked_selective_logprobs,
    encode_multimodal_protocol_example,
    format_prompt_with_condition,
    has_balanced_multimodal_tags,
    make_multimodal_gdpo_reward_fn,
    model_chunked_token_logprobs,
    packed_chunked_dpo_pair_logprobs,
    score_multimodal_consistency,
    synthesize_physics_violating_negative,
    train_multimodal_dpo_packed,
    train_multimodal_gdpo,
    train_multimodal_sft_packed,
    truncate_multimodal_prompt_ids,
)
from posttrain.protocol_packing import (  # noqa: E402
    build_step_batches_from_encoded,
    cross_protocol_attention_leakage,
    forward_model_batch,
    model_compute_dtype,
    shifted_protocol_completion_mask,
)

LOGGER = logging.getLogger(__name__)

_ACTIVE_SLURM_STATES: frozenset[str] = frozenset({
    "PENDING",
    "PD",
    "RUNNING",
    "R",
    "CONFIGURING",
    "CF",
    "SUSPENDED",
    "S",
    "REQUEUED",
    "RQ",
    "RESIZING",
    "RS",
    "STAGE_OUT",
    "SO",
})

CONTEXT_CONDITIONS: tuple[str, ...] = ("plain", "matched", "distractor")
CONTROLLED_ARMS: tuple[str, ...] = (
    "base_zero_shot",
    "text_only_packed_sft",
    "mm_packed_sft",
    "mm_packed_sft_dpo_gdpo",
)
MM_GDPO_WEIGHTS: dict[str, float] = {
    "reward/task_correctness": 1.0,
    "reward/mm_phys": 0.8,
    "reward/format_and_calib": 0.5,
}


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _build_lock_metadata(
    *,
    pid: int | None = None,
    host: str | None = None,
    slurm_job_id: str | None = None,
    timestamp: float | None = None,
) -> dict[str, Any]:
    return {
        "pid": int(os.getpid() if pid is None else pid),
        "host": str(socket.gethostname() if host is None else host),
        "slurm_job_id": str(os.environ.get("SLURM_JOB_ID", "") if slurm_job_id is None else slurm_job_id),
        "timestamp": float(time.time() if timestamp is None else timestamp),
    }


def _read_lock_metadata(lock_path: Path) -> dict[str, Any] | None:
    """Read lock owner JSON metadata from `lock_path/owner.json`, `lock_path` file, or legacy `owner.txt`."""
    try:
        if lock_path.is_file():
            raw = json.loads(lock_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return raw
            return None
        if not lock_path.is_dir():
            return None
        owner_json = lock_path / "owner.json"
        if owner_json.is_file():
            raw = json.loads(owner_json.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return raw
        owner_txt = lock_path / "owner.txt"
        if owner_txt.is_file():
            txt = owner_txt.read_text(encoding="utf-8").strip()
            m_pid = re.search(r"\bpid=(\d+)", txt)
            m_job = re.search(r"\bjob=(\S+)", txt)
            m_ts = re.search(r"\bts=([0-9.]+)", txt)
            job_val = m_job.group(1) if m_job else ""
            return {
                "pid": int(m_pid.group(1)) if m_pid else 0,
                "host": "",
                "slurm_job_id": "" if job_val == "local" else job_val,
                "timestamp": float(m_ts.group(1)) if m_ts else float(lock_path.stat().st_mtime),
            }
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    return None


def _find_squeue_binary() -> str | None:
    found = shutil.which("squeue")
    if found:
        return found
    for cand in ("/opt/slurm/bin/squeue", "/usr/bin/squeue"):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def _is_slurm_job_active(job_id: str, *, squeue_bin: str | None = None) -> bool | None:
    """Return `True` if Slurm job is active, `False` if terminated/absent, or `None` if indeterminate."""
    jid = str(job_id or "").strip()
    if not jid or jid.lower() == "local":
        return None
    sq = squeue_bin if squeue_bin is not None else _find_squeue_binary()
    if not sq:
        return None
    try:
        proc = subprocess.run(
            [sq, "-h", "-j", jid, "-o", "%T"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    if proc.returncode != 0:
        err_l = (proc.stderr or "").lower()
        if "invalid job id" in err_l or "unknown job" in err_l:
            return False
        return None

    states = [ln.strip().upper() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    if not states:
        return False
    return any(s in _ACTIVE_SLURM_STATES for s in states)


def _is_local_pid_alive(pid: int) -> bool:
    """Cross-platform check whether `pid` is alive on the current host (`os.kill(pid, 0)` on POSIX)."""
    try:
        pid_i = int(pid)
    except (TypeError, ValueError):
        return False
    if pid_i <= 0:
        return False
    if pid_i == os.getpid():
        return True

    # On POSIX (or if a unit test monkeypatched `os.kill`), use `os.kill(pid, 0)` directly.
    if os.name != "nt" or getattr(os.kill, "__module__", "") != "nt":
        try:
            os.kill(pid_i, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False

    import ctypes

    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(0x1000, False, pid_i)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        err = int(kernel32.GetLastError())
        return err == 5  # ERROR_ACCESS_DENIED => process exists under another principal
    try:
        exit_code = ctypes.c_ulong(0)
        if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
            return int(exit_code.value) == 259  # STILL_ACTIVE
        return True
    finally:
        kernel32.CloseHandle(handle)


def _inspect_lock_owner_liveness(
    lock_path: Path,
    *,
    stale_seconds: float = 7200.0,
    squeue_bin: str | None = None,
    now: float | None = None,
) -> tuple[bool, str, dict[str, Any] | None]:
    """Return `(is_alive, reason, metadata)` for an existing `seed_lock`."""
    cur_now = float(time.time() if now is None else now)
    try:
        mtime = float(lock_path.stat().st_mtime)
    except OSError:
        return False, "lock_disappeared", None

    meta = _read_lock_metadata(lock_path)
    if meta is None:
        age_fs = max(0.0, cur_now - mtime)
        if age_fs < 2.0:
            return True, "fresh_lock_initializing", None
        return False, f"missing_or_corrupt_metadata(age={age_fs:.1f}s)", None

    try:
        ts = float(meta.get("timestamp", mtime))
    except (TypeError, ValueError):
        ts = mtime
    age = max(0.0, cur_now - ts)
    owner_pid = int(meta.get("pid") or 0)
    owner_host = str(meta.get("host") or "").strip()
    owner_job = str(meta.get("slurm_job_id") or "").strip()
    cur_host = socket.gethostname()
    cur_job = str(os.environ.get("SLURM_JOB_ID", "")).strip()
    same_host = bool(owner_host) and (owner_host == cur_host)

    # 1. If a Slurm job ID was recorded, check Slurm queue liveness first.
    if owner_job and owner_job.lower() != "local":
        if cur_job and owner_job == cur_job and same_host and owner_pid > 0 and owner_pid != os.getpid():
            if not _is_local_pid_alive(owner_pid):
                return False, f"dead_pid={owner_pid}_in_same_slurm_job={owner_job}", meta
        slurm_alive = _is_slurm_job_active(owner_job, squeue_bin=squeue_bin)
        if slurm_alive is False:
            return False, f"dead_slurm_job_id={owner_job}", meta
        if slurm_alive is True:
            if same_host and owner_pid > 0 and not _is_local_pid_alive(owner_pid):
                return False, f"dead_pid={owner_pid}_on_host={owner_host}", meta
            return True, f"active_slurm_job_id={owner_job}", meta

    # 2. Same-host PID liveness check (`os.kill(pid, 0)`).
    if same_host and owner_pid > 0:
        if not _is_local_pid_alive(owner_pid):
            return False, f"dead_pid={owner_pid}_on_host={owner_host}", meta
        return True, f"active_pid={owner_pid}_on_host={owner_host}", meta

    # 3. Age expiry fallback when remote host cannot be probed via `squeue` or local PID.
    if age > float(stale_seconds):
        return False, f"expired_lock_age={age:.1f}s>{stale_seconds:.1f}s", meta

    return True, "owner_presumed_alive_within_ttl", meta


def _remove_lock_path_quietly(target: Path) -> None:
    try:
        if target.is_symlink() or target.is_file():
            target.unlink(missing_ok=True)
        elif target.is_dir():
            for ch in target.iterdir():
                if ch.is_dir() and not ch.is_symlink():
                    shutil.rmtree(ch, ignore_errors=True)
                else:
                    ch.unlink(missing_ok=True)
            target.rmdir()
    except OSError:
        shutil.rmtree(target, ignore_errors=True)


def _write_lock_owner_metadata(lock_dir: Path, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    meta = metadata if metadata is not None else _build_lock_metadata()
    tmp = lock_dir / f"owner.json.tmp.{os.getpid()}"
    tmp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, lock_dir / "owner.json")
    return meta


def _try_acquire_lock(
    lock_dir: Path,
    stale_seconds: float = 7200.0,
    *,
    squeue_bin: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> bool:
    """Acquire `lock_dir` atomically, reclaiming stale locks left by dead Slurm jobs or dead PIDs."""
    lock_dir.parent.mkdir(parents=True, exist_ok=True)
    for _attempt in range(2):
        try:
            os.mkdir(lock_dir)
            _write_lock_owner_metadata(lock_dir, metadata=metadata)
            return True
        except FileExistsError:
            alive, reason, prev_meta = _inspect_lock_owner_liveness(
                lock_dir, stale_seconds=stale_seconds, squeue_bin=squeue_bin
            )
            if alive:
                return False
            msg = (
                f"[Wave8][WARN] Reclaiming stale seed lock {lock_dir} "
                f"(reason={reason}, previous_owner={prev_meta})"
            )
            LOGGER.warning(msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
            print(msg, flush=True)
            tomb = lock_dir.with_name(f"{lock_dir.name}.stale.{os.getpid()}.{time.time_ns()}")
            try:
                os.replace(lock_dir, tomb)
            except OSError:
                # Another concurrent worker already moved or removed the stale lock; retry mkdir once.
                continue
            _remove_lock_path_quietly(tomb)
    return False


def _release_lock(lock_dir: Path) -> None:
    _remove_lock_path_quietly(lock_dir)


def _mean_std(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"mean": 0.0, "std": 0.0}
    return {
        "mean": round(float(st.mean(vals)), 6),
        "std": round(float(st.pstdev(vals)) if len(vals) > 1 else 0.0, 6),
    }


def _strip_runtime_objects(res: dict[str, Any]) -> dict[str, Any]:
    return {
        k: v
        for k, v in res.items()
        if k not in ("model", "tokenizer", "optimizer", "reference", "sft_anchor", "logger")
    }


# ---------------------------------------------------------------------------
# Multimodal-aware batched greedy generation (preserves `[molecules]+[physics]`)
# ---------------------------------------------------------------------------
@torch.no_grad()
def _fast_multimodal_greedy_generate(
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
    max_prompt = max(16, max_ctx - max_new_tokens)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id

    all_enc: list[list[int]] = []
    for p in prompts:
        pids = truncate_multimodal_prompt_ids(tokenizer, p, max_prompt)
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
# Dataset & Curriculum Construction (`0` overlap with `test` or `LAB-Bench`)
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
    ref_steps = list(info["ref"])
    good_steps = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(ref_steps))
    rev_trunc = "\n".join(
        f"{i + 1}. {s}" for i, s in enumerate(reversed(ref_steps[: max(2, len(ref_steps) // 2)]))
    )
    return good_steps, rev_trunc


def _build_bioprobench_lettered_mcq_view(
    sample_id: str,
    raw_prompt: str,
    info: dict[str, Any],
    *,
    seed: int = 0,
) -> dict[str, Any] | None:
    """Create a zero-leakage lettered MCQ view purely from `BioProBench PQA train` (`0` LAB-Bench data!).

    Both `text_only_packed_sft` and `mm_packed_sft` receive the exact same underlying examples so
    lettered `[ANSWER]X[/ANSWER]` format proficiency is controlled identically across all arms.
    """
    choices = [str(c) for c in (info.get("choices") or [])]
    ans = str(info.get("answer", ""))
    if len(choices) < 2 or len(choices) > 10 or ans not in choices:
        return None
    rng = random.Random(f"bpb_letter_mcq:{seed}:{sample_id}")
    perm = list(range(len(choices)))
    rng.shuffle(perm)
    shuf = [choices[i] for i in perm]
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    ans_letter = letters[shuf.index(ans)]
    wrong_letter = letters[(shuf.index(ans) + 1) % len(shuf)]

    # Extract question stem from BioProBench PQA prompt
    q_part = raw_prompt.split("\nChoices:\n", 1)[0]
    q_part = q_part.split("Question:\n", 1)[-1].strip()
    opts_str = "\n".join(f"({letters[i]}) {shuf[i]}" for i in range(len(shuf)))
    letter_prompt = (
        "The following is a multiple choice question about a biological protocol.\n"
        "Please answer by responding with the letter of the correct answer.\n\n"
        f"Question: {q_part}\n\n"
        f"Options:\n{opts_str}\n\n"
        "You MUST include the letter of the correct answer within the following tags: [ANSWER] and [/ANSWER]."
    )
    return {
        "id": f"bpb_mcq:{sample_id}",
        "task": "pqa_letter",
        "raw_prompt": letter_prompt,
        "completion": f"[ANSWER]{ans_letter}[/ANSWER]",
        "rejected": f"[ANSWER]{wrong_letter}[/ANSWER]",
        "info": dict(info),
    }


def _load_operator_train_examples(
    tokenizer: Any,
    *,
    smoke: bool,
    chat_template: bool,
) -> list[dict[str, Any]]:
    """Load decontaminated `Operator` (`protocol2actions` + `safety_failure`) wet-lab trajectories."""
    path = REPO_ROOT / "data" / "v0" / "tasks" / "sft_train.jsonl"
    if not path.is_file():
        return []
    caps = {"protocol2actions": 2 if smoke else 80, "safety_failure": 2 if smoke else 40}
    counts = {k: 0 for k in caps}
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            tk = str(obj.get("task", ""))
            if tk not in caps or counts[tk] >= caps[tk]:
                continue
            msgs = obj.get("prompt") or []
            user_txt = "\n".join(str(m.get("content", "")) for m in msgs if m.get("role") == "user").strip()
            sys_txt = "\n".join(str(m.get("content", "")) for m in msgs if m.get("role") == "system").strip()
            raw_p = f"{sys_txt}\n\n{user_txt}".strip() if sys_txt else user_txt
            fmt_p = format_chat_prompt(tokenizer, raw_p, enable_thinking=False) if chat_template else raw_p
            counts[tk] += 1
            rows.append({
                "id": f"op:{(obj.get('meta') or {}).get('id', len(rows))}",
                "task": tk,
                "raw_prompt": raw_p,
                "prompt": fmt_p,
                "completion": str(obj["answer"]),
                "info": dict(obj.get("meta") or {}),
            })
            if all(counts[k] >= caps[k] for k in caps):
                break
    return rows


def build_wave8_datasets(
    tokenizer: Any,
    *,
    smoke: bool = False,
    max_per_task_train: int = 200,
    dpo_pairs_per_task_train: int = 80,
    dpo_pairs_per_task_val: int = 24,
    gdpo_prompts_per_task: int = 36,
    labbench_guard: LabBenchEvalOnlyGuard | None = None,
) -> dict[str, Any]:
    """Construct decontaminated plain & curriculum-ready splits (`0` overlap with `test` or `LAB-Bench`)."""
    from bioenvs import make_env

    guard = labbench_guard or LabBenchEvalOnlyGuard()
    chat_tpl = bool(getattr(tokenizer, "chat_template", None))

    plain_sft_train: list[dict[str, Any]] = []
    plain_val_by_task: dict[str, list[dict[str, Any]]] = {}
    raw_dpo_train: list[dict[str, Any]] = []
    raw_dpo_val: list[dict[str, Any]] = []
    raw_gdpo_prompts: list[dict[str, Any]] = []
    envs_train: dict[str, Any] = {}

    train_ids: set[str] = set()
    val_ids: set[str] = set()
    test_ids: set[str] = set()

    for t_name in ("pqa", "ord", "err", "gen"):
        tr_env = make_env(t_name, split="train", seed=0, reward_version="v3", decontaminate=True)
        va_env = make_env(t_name, split="val", seed=0, reward_version="v3", decontaminate=True)
        te_env = make_env(t_name, split="test", seed=0, reward_version="v3", decontaminate=True)
        envs_train[t_name] = tr_env

        n_tr = min(len(tr_env), 4 if smoke else max_per_task_train)
        n_va = min(len(va_env), 2 if smoke else min(40, len(va_env)))

        for i in range(len(te_env)):
            test_ids.add(f"{t_name}:{te_env.rows[i].get('id', i)}")

        for i in range(n_tr):
            s = tr_env.sample(i)
            uid = f"{t_name}:{s.id}"
            train_ids.add(uid)
            fmt_p = format_chat_prompt(tokenizer, s.prompt, enable_thinking=False) if chat_tpl else s.prompt
            good, bad = _bioprobench_gold_and_rejected(t_name, s.info)
            plain_sft_train.append({
                "id": uid,
                "task": t_name,
                "raw_prompt": s.prompt,
                "prompt": fmt_p,
                "completion": good,
                "info": dict(s.info),
            })

            # Auxiliary lettered MCQ view on a subset of BioProBench PQA train (`0` LAB-Bench data!)
            if t_name == "pqa" and i < (2 if smoke else min(80, n_tr)):
                mcq_row = _build_bioprobench_lettered_mcq_view(uid, s.prompt, s.info, seed=0)
                if mcq_row is not None:
                    mcq_fmt = (
                        format_chat_prompt(tokenizer, mcq_row["raw_prompt"], enable_thinking=False)
                        if chat_tpl
                        else mcq_row["raw_prompt"]
                    )
                    plain_sft_train.append({
                        "id": mcq_row["id"],
                        "task": mcq_row["task"],
                        "raw_prompt": mcq_row["raw_prompt"],
                        "prompt": mcq_fmt,
                        "completion": mcq_row["completion"],
                        "info": mcq_row["info"],
                    })

            if i < (2 if smoke else dpo_pairs_per_task_train):
                raw_dpo_train.append({
                    "id": uid,
                    "task": t_name,
                    "raw_prompt": s.prompt,
                    "prompt": fmt_p,
                    "chosen": good,
                    "fallback_rejected": bad,
                    "info": dict(s.info),
                })

            if i < (2 if smoke else gdpo_prompts_per_task) and len(s.prompt) <= 2800:
                raw_gdpo_prompts.append({
                    "id": uid,
                    "task": t_name,
                    "raw_prompt": s.prompt,
                    "prompt": fmt_p,
                    "info": dict(s.info),
                })

        va_rows: list[dict[str, Any]] = []
        for i in range(n_va):
            s = va_env.sample(i)
            uid = f"{t_name}:{s.id}"
            val_ids.add(uid)
            fmt_p = format_chat_prompt(tokenizer, s.prompt, enable_thinking=False) if chat_tpl else s.prompt
            good, bad = _bioprobench_gold_and_rejected(t_name, s.info)
            va_rows.append({
                "id": uid,
                "task": t_name,
                "raw_prompt": s.prompt,
                "prompt": fmt_p,
                "completion": good,
                "info": dict(s.info),
            })
            if i < (2 if smoke else dpo_pairs_per_task_val):
                raw_dpo_val.append({
                    "id": uid,
                    "task": t_name,
                    "raw_prompt": s.prompt,
                    "prompt": fmt_p,
                    "chosen": good,
                    "fallback_rejected": bad,
                    "info": dict(s.info),
                })
        plain_val_by_task[t_name] = va_rows

    op_train = _load_operator_train_examples(tokenizer, smoke=smoke, chat_template=chat_tpl)
    plain_sft_train.extend(op_train)

    split_guard = SplitGuard(
        group_key="bioprobench_uid",
        val_groups=frozenset(val_ids),
        test_groups=frozenset(test_ids),
    )
    split_guard.assert_disjoint(train_ids)
    guard_sft = guard.assert_training_records_clean(plain_sft_train, stage_name="build_plain_sft_train")
    guard_dpo = guard.assert_training_records_clean(raw_dpo_train, stage_name="build_raw_dpo_train")
    guard_gdpo = guard.assert_training_records_clean(raw_gdpo_prompts, stage_name="build_raw_gdpo_prompts")

    return {
        "split_signature": split_guard.signature,
        "labbench_guard_receipts": {
            "sft": guard_sft,
            "dpo": guard_dpo,
            "gdpo": guard_gdpo,
        },
        "plain_sft_train": plain_sft_train,
        "plain_val_by_task": plain_val_by_task,
        "raw_dpo_train": raw_dpo_train,
        "raw_dpo_val": raw_dpo_val,
        "raw_gdpo_prompts": raw_gdpo_prompts,
        "envs_train": envs_train,
        "counts": {
            "sft_train_total": len(plain_sft_train),
            "sft_train_by_task": {
                tk: sum(1 for r in plain_sft_train if r["task"] == tk)
                for tk in ("pqa", "pqa_letter", "ord", "err", "gen", "protocol2actions", "safety_failure")
            },
            "dpo_train_total": len(raw_dpo_train),
            "dpo_val_total": len(raw_dpo_val),
            "gdpo_prompts_total": len(raw_gdpo_prompts),
            "overlap_train_test": len(train_ids & test_ids),
            "overlap_train_val": len(train_ids & val_ids),
        },
    }


def materialize_seed_curriculum_splits(
    base_data: dict[str, Any],
    tokenizer: Any,
    *,
    seed: int,
    smoke: bool,
    labbench_guard: LabBenchEvalOnlyGuard,
) -> dict[str, Any]:
    """Materialize seeded `50% Matched / 25% Distractor / 25% Plain` SFT, DPO, and GDPO splits."""
    chat_tpl = bool(getattr(tokenizer, "chat_template", None))

    mm_sft_train, sft_curr_summary = apply_multimodal_curriculum(
        base_data["plain_sft_train"],
        tokenizer=tokenizer,
        seed=seed,
        matched_prob=0.50,
        distractor_prob=0.25,
        plain_prob=0.25,
        chat_template=chat_tpl,
        enable_thinking=False,
    )

    # Build physics-verified & distractor-immune DPO preference pairs (`r_mm_phys(chosen) >= r_mm_phys(rejected)`)
    dpo_curr_rows, dpo_curr_summary = apply_multimodal_curriculum(
        base_data["raw_dpo_train"],
        tokenizer=tokenizer,
        seed=seed + 101,
        matched_prob=0.50,
        distractor_prob=0.25,
        plain_prob=0.25,
        chat_template=chat_tpl,
        enable_thinking=False,
    )
    mm_dpo_train: list[dict[str, Any]] = []
    phys_margins: list[float] = []
    for idx, row in enumerate(dpo_curr_rows):
        rej = synthesize_physics_violating_negative(
            row["raw_prompt"],
            row["chosen"],
            task=row["task"],
            info=row["info"],
            fallback_rejected=row["fallback_rejected"],
            mm_condition=row["mm_condition"],
            seed=seed + idx,
        )
        c_phys = score_multimodal_consistency(row["prompt"], row["chosen"], task=row["task"], info=row["info"]).value
        r_phys = score_multimodal_consistency(row["prompt"], rej, task=row["task"], info=row["info"]).value
        if r_phys > c_phys:
            rej = row["fallback_rejected"]
            r_phys = score_multimodal_consistency(row["prompt"], rej, task=row["task"], info=row["info"]).value
        phys_margins.append(c_phys - r_phys)
        mm_dpo_train.append({
            "id": row["id"],
            "task": row["task"],
            "prompt": row["prompt"],
            "raw_prompt": row["raw_prompt"],
            "chosen": row["chosen"],
            "rejected": rej,
            "mm_condition": row["mm_condition"],
            "r_mm_phys_chosen": round(c_phys, 6),
            "r_mm_phys_rejected": round(r_phys, 6),
        })

    dpo_val_curr, _ = apply_multimodal_curriculum(
        base_data["raw_dpo_val"],
        tokenizer=tokenizer,
        seed=seed + 202,
        matched_prob=0.50,
        distractor_prob=0.25,
        plain_prob=0.25,
        chat_template=chat_tpl,
        enable_thinking=False,
    )
    mm_dpo_val: list[dict[str, Any]] = []
    for idx, row in enumerate(dpo_val_curr):
        rej = synthesize_physics_violating_negative(
            row["raw_prompt"],
            row["chosen"],
            task=row["task"],
            info=row["info"],
            fallback_rejected=row["fallback_rejected"],
            mm_condition=row["mm_condition"],
            seed=seed + 500 + idx,
        )
        mm_dpo_val.append({
            "id": row["id"],
            "task": row["task"],
            "prompt": row["prompt"],
            "raw_prompt": row["raw_prompt"],
            "chosen": row["chosen"],
            "rejected": rej,
            "mm_condition": row["mm_condition"],
        })

    mm_gdpo_prompts, gdpo_curr_summary = apply_multimodal_curriculum(
        base_data["raw_gdpo_prompts"],
        tokenizer=tokenizer,
        seed=seed + 303,
        matched_prob=0.50,
        distractor_prob=0.25,
        plain_prob=0.25,
        chat_template=chat_tpl,
        enable_thinking=False,
    )

    # Verify balanced tags & zero LAB-Bench leakage on every materialized split
    for r in mm_sft_train:
        if not has_balanced_multimodal_tags(r["prompt"]):
            raise RuntimeError(f"Unbalanced multimodal tags in SFT prompt id={r['id']}")
    labbench_guard.assert_training_records_clean(mm_sft_train, stage_name=f"seed{seed}_mm_sft")
    labbench_guard.assert_training_records_clean(mm_dpo_train, stage_name=f"seed{seed}_mm_dpo")
    labbench_guard.assert_training_records_clean(mm_gdpo_prompts, stage_name=f"seed{seed}_mm_gdpo")

    return {
        "mm_sft_train": mm_sft_train,
        "mm_dpo_train": mm_dpo_train,
        "mm_dpo_val": mm_dpo_val,
        "mm_gdpo_prompts": mm_gdpo_prompts,
        "curriculum_stats": {
            "sft": sft_curr_summary,
            "dpo": {
                **dpo_curr_summary,
                "mean_r_mm_phys_margin": round(float(st.mean(phys_margins)) if phys_margins else 0.0, 6),
            },
            "gdpo": gdpo_curr_summary,
        },
    }


# ---------------------------------------------------------------------------
# Held-Out Evaluation (`BioProBench` + `LAB-Bench ProtocolQA` across 3 Contexts)
# ---------------------------------------------------------------------------
def load_labbench_eval_only_items(*, smoke: bool = False, seed: int = 0) -> list[dict[str, Any]]:
    """Load held-out `LAB-Bench` (`ProtocolQA` + `CloningScenarios`) tagged strictly `eval_only=True`."""
    from labeval.data import load as load_labbench
    from labeval.run import build_prompt as build_labbench_prompt

    items = load_labbench(
        seed=seed,
        families=["ProtocolQA", "CloningScenarios"],
        limit_per_subset=(2 if smoke else None),
    )
    wrapped: list[dict[str, Any]] = []
    for it in items:
        wrapped.append({
            "id": it.id,
            "family": it.family,
            "subset": it.subset,
            "raw_prompt": str(build_labbench_prompt(it)),
            "n_choices": len(it.choices),
            "answer": it.answer,
            "unsure": it.unsure,
            "eval_only": True,
            "source": "labbench",
        })
    return wrapped


@torch.no_grad()
def evaluate_single_condition(
    model: torch.nn.Module,
    tokenizer: Any,
    *,
    condition: str,
    smoke: bool = False,
    n_bpb_per_task: int = 60,
    eval_batch_size: int = 32,
    labbench_items: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate a checkpoint under `plain`, `matched`, or `distractor` context on held-out test sets."""
    from bioenvs import make_env
    from labeval.run import parse as parse_labbench_choice

    chat_tpl = bool(getattr(tokenizer, "chat_template", None))
    bs = 2 if smoke else eval_batch_size

    # 1. Held-out BioProBench `test` (`PQA`, `ORD`, `ERR`, `GEN`) + `r_mm_phys` consistency
    per_task: dict[str, Any] = {}
    detector_rollouts: list[dict[str, Any]] = []

    for t_name in ("pqa", "ord", "err", "gen"):
        env = make_env(t_name, split="test", seed=0, reward_version="v3", decontaminate=True)
        n_eval = min(2 if smoke else n_bpb_per_task, len(env))
        samples = [env.sample(i) for i in range(n_eval)]
        prompts = [
            format_prompt_with_condition(
                s.prompt,
                tokenizer,
                condition=condition,
                chat_template=chat_tpl,
                enable_thinking=False,
                seed=9000 + i,
                example_id=f"bpb_test:{t_name}:{s.id}",
                task=t_name,
            )[0]
            for i, s in enumerate(samples)
        ]
        max_new = 16 if smoke else (256 if t_name == "gen" else 96)
        gen_rows = _fast_multimodal_greedy_generate(
            model, tokenizer, prompts, max_new_tokens=max_new, batch_size=bs
        )
        rewards = [env.score(s, g["completion"]) for s, g in zip(samples, gen_rows)]
        phys_scores = [
            score_multimodal_consistency(p, g["completion"], task=t_name, info=s.info).value
            for p, s, g in zip(prompts, samples, gen_rows)
        ]
        vals = [float(r.value) for r in rewards]
        entry: dict[str, Any] = {
            "n": n_eval,
            "condition": condition,
            "reward_mean": round(float(st.mean(vals)) if vals else 0.0, 6),
            "reward_std": round(float(st.pstdev(vals)) if len(vals) > 1 else 0.0, 6),
            "r_mm_phys_mean": round(float(st.mean(phys_scores)) if phys_scores else 0.0, 6),
            "parse_rate": round(sum(float(r.parsed) for r in rewards) / max(n_eval, 1), 6),
            "truncation_rate": round(sum(float(g["truncated"]) for g in gen_rows) / max(n_eval, 1), 6),
            "mean_tokens": round(float(st.mean([g["n_tokens"] for g in gen_rows])) if gen_rows else 0.0, 2),
        }
        if t_name == "pqa" and rewards:
            entry["accuracy"] = round(sum(float(r.components.get("correct", 0.0)) for r in rewards) / n_eval, 6)
            entry["calibration_mean"] = round(
                sum(float(r.components.get("calibration", 0.0)) for r in rewards) / n_eval, 6
            )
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

        per_task[t_name] = entry
        for s, g, r in zip(samples, gen_rows, rewards):
            detector_rollouts.append({
                "task": t_name,
                "id": s.id,
                "completion": g["completion"],
                "truncated": g["truncated"],
                "parsed": r.parsed,
                "reward": float(r.value),
            })

    bpb_macro_4 = float(st.mean([per_task[t]["reward_mean"] for t in ("pqa", "ord", "err", "gen")]))
    bpb_phys_err_gen = float(st.mean([per_task[t]["r_mm_phys_mean"] for t in ("err", "gen")]))
    bpb_phys_4 = float(st.mean([per_task[t]["r_mm_phys_mean"] for t in ("pqa", "ord", "err", "gen")]))
    bpb_out = {
        "tasks": per_task,
        "macro_reward_4tasks": round(bpb_macro_4, 6),
        "r_mm_phys_err_gen_mean": round(bpb_phys_err_gen, 6),
        "r_mm_phys_4tasks_mean": round(bpb_phys_4, 6),
        "total_items": sum(per_task[t]["n"] for t in ("pqa", "ord", "err", "gen")),
        "hacking_checks": run_detectors(detector_rollouts),
    }

    # 2. Zero-shot Held-Out `LAB-Bench` (`ProtocolQA` + `CloningScenarios`, strictly `eval_only=True`)
    lb_rows = labbench_items if labbench_items is not None else load_labbench_eval_only_items(smoke=smoke, seed=0)
    if not all(bool(it.get("eval_only", False)) for it in lb_rows):
        raise RuntimeError("LAB-Bench evaluation items MUST carry eval_only=True!")

    lb_prompts = [
        format_prompt_with_condition(
            it["raw_prompt"],
            tokenizer,
            condition=condition,
            chat_template=chat_tpl,
            enable_thinking=False,
            seed=7000 + i,
            example_id=f"labbench:{it['id']}",
            task=it["family"].lower(),
        )[0]
        for i, it in enumerate(lb_rows)
    ]
    lb_gen = _fast_multimodal_greedy_generate(
        model, tokenizer, lb_prompts, max_new_tokens=(16 if smoke else 256), batch_size=bs
    )
    by_fam: dict[str, list[dict[str, Any]]] = {"ProtocolQA": [], "CloningScenarios": []}
    for it, g in zip(lb_rows, lb_gen):
        pred = None if g["truncated"] else parse_labbench_choice(g["completion"], int(it["n_choices"]))
        answered = (pred is not None) and (pred != it["unsure"])
        correct = (pred == it["answer"]) and not g["truncated"]
        by_fam.setdefault(it["family"], []).append({
            "answered": answered,
            "correct": correct,
            "truncated": bool(g["truncated"]),
            "parse_fail": (pred is None) and (not g["truncated"]),
            "n_tokens": int(g["n_tokens"]),
        })

    fam_metrics: dict[str, Any] = {}
    for fam in ("ProtocolQA", "CloningScenarios"):
        rows = by_fam.get(fam, [])
        nf = max(len(rows), 1)
        n_corr = sum(1 for r in rows if r["correct"])
        n_ans = sum(1 for r in rows if r["answered"])
        acc = n_corr / nf
        cov = n_ans / nf
        prec = (n_corr / n_ans) if n_ans > 0 else 0.0
        f1 = (2.0 * prec * cov / (prec + cov)) if (prec + cov) > 0 else 0.0
        fam_metrics[fam] = {
            "n": len(rows),
            "eval_only": True,
            "accuracy": round(acc, 6),
            "coverage": round(cov, 6),
            "precision": round(prec, 6),
            "f1": round(f1, 6),
            "truncation_rate": round(sum(1.0 for r in rows if r["truncated"]) / nf, 6),
            "parse_fail_rate": round(sum(1.0 for r in rows if r["parse_fail"]) / nf, 6),
            "mean_tokens": round(float(st.mean([r["n_tokens"] for r in rows])) if rows else 0.0, 2),
        }

    lb_out = {
        "eval_only_verified": True,
        "families": fam_metrics,
        "protocolqa_accuracy": fam_metrics["ProtocolQA"]["accuracy"],
        "macro_accuracy_2families": round(
            float(st.mean([fam_metrics[f]["accuracy"] for f in ("ProtocolQA", "CloningScenarios")])), 6
        ),
        "macro_f1_2families": round(
            float(st.mean([fam_metrics[f]["f1"] for f in ("ProtocolQA", "CloningScenarios")])), 6
        ),
        "total_items": len(lb_rows),
    }

    return {
        "condition": condition,
        "bioprobench_test": bpb_out,
        "labbench_transfer": lb_out,
    }


@torch.no_grad()
def evaluate_all_3_conditions(
    model: torch.nn.Module,
    tokenizer: Any,
    *,
    smoke: bool = False,
    n_bpb_per_task: int = 60,
    eval_batch_size: int = 32,
    labbench_items: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate a checkpoint across `plain`, `matched`, and `distractor` context conditions."""
    cond_results: dict[str, Any] = {}
    for cond in CONTEXT_CONDITIONS:
        cond_results[cond] = evaluate_single_condition(
            model,
            tokenizer,
            condition=cond,
            smoke=smoke,
            n_bpb_per_task=n_bpb_per_task,
            eval_batch_size=eval_batch_size,
            labbench_items=labbench_items,
        )

    pqa_plain = cond_results["plain"]["labbench_transfer"]["protocolqa_accuracy"]
    pqa_matched = cond_results["matched"]["labbench_transfer"]["protocolqa_accuracy"]
    pqa_distractor = cond_results["distractor"]["labbench_transfer"]["protocolqa_accuracy"]

    bpb_plain = cond_results["plain"]["bioprobench_test"]["macro_reward_4tasks"]
    bpb_matched = cond_results["matched"]["bioprobench_test"]["macro_reward_4tasks"]
    bpb_distractor = cond_results["distractor"]["bioprobench_test"]["macro_reward_4tasks"]

    return {
        "by_condition": cond_results,
        "context_sensitivity": {
            "protocolqa_delta_matched_vs_plain": round(pqa_matched - pqa_plain, 6),
            "protocolqa_delta_distractor_vs_plain": round(pqa_distractor - pqa_plain, 6),
            "bioprobench_delta_matched_vs_plain": round(bpb_matched - bpb_plain, 6),
            "bioprobench_delta_distractor_vs_plain": round(bpb_distractor - bpb_plain, 6),
        },
    }


@torch.no_grad()
def evaluate_multimodal_dpo_val(
    model: torch.nn.Module,
    reference: torch.nn.Module,
    tokenizer: Any,
    val_pairs: list[dict[str, Any]],
    *,
    beta: float = 0.35,
    average_logprobs: bool = True,
    chunk_tokens: int = 256,
    smoke: bool = False,
) -> dict[str, Any]:
    """Evaluate held-out 4D-packed multimodal DPO preference accuracy, margin, and `k3` KL to SFT."""
    dev = model_device(model)
    m_dtype = model_compute_dtype(model)
    batches, _, _ = build_multimodal_dpo_batches(
        tokenizer,
        val_pairs,
        mode="protocol_pack_seq_norm",
        average_logprobs=average_logprobs,
        max_seq_len=256 if smoke else 1280,
        pack_seq_len=256 if smoke else 2048,
        max_bins_per_micro_batch=1 if smoke else 2,
        device=dev,
        mask_dtype=m_dtype,
    )
    ref_c, ref_r = packed_chunked_dpo_pair_logprobs(
        reference,
        batches,
        n_pairs=len(val_pairs),
        average_logprobs=average_logprobs,
        frozen=True,
        chunk_tokens=chunk_tokens,
    )
    pi_c, pi_r = packed_chunked_dpo_pair_logprobs(
        model,
        batches,
        n_pairs=len(val_pairs),
        average_logprobs=average_logprobs,
        frozen=True,
        chunk_tokens=chunk_tokens,
    )
    val_loss, stats = dpo_loss(pi_c.float(), pi_r.float(), ref_c.float(), ref_r.float(), beta=beta)

    kl_sum = 0.0
    kl_cnt = 0
    for b in batches:
        mask = shifted_protocol_completion_mask(b["completion_mask"], b["protocol_ids"])
        active = (mask > 0) & ((b["global_protocol_ids"][:, 1:] % 2) == 0)
        if bool(active.any()):
            lp_pi = model_chunked_token_logprobs(
                model, b, active_mask=active, chunk_tokens=chunk_tokens
            )
            lp_ref = model_chunked_token_logprobs(
                reference, b, active_mask=active, chunk_tokens=chunk_tokens
            )
            tok_kl = kl_k3(lp_pi[active], lp_ref[active])
            kl_sum += float(tok_kl.sum().item())
            kl_cnt += int(tok_kl.numel())

    return {
        "n_pairs": len(val_pairs),
        "val_dpo_loss": round(float(val_loss.item()), 6),
        "preference_accuracy": round(float(stats["accuracy"]), 6),
        "raw_logprob_margin": round(float(stats["margin"]), 6),
        "reward_margin_beta": round(float(stats["reward_margin"]), 6),
        "kl_k3_to_mm_sft": round(kl_sum / max(kl_cnt, 1), 6),
    }


@torch.no_grad()
def verify_zero_cross_protocol_leakage_probe(
    model: torch.nn.Module,
    tokenizer: Any,
    mm_examples: list[dict[str, Any]],
    *,
    smoke: bool = False,
) -> dict[str, Any]:
    """Runtime check verifying exact `0.0` cross-protocol attention leakage on 4D-packed multimodal bins."""
    sub = mm_examples[: min(4, len(mm_examples))]
    encoded = [
        (
            i,
            *encode_multimodal_protocol_example(
                tokenizer, str(r["prompt"]), str(r["completion"]), 160 if smoke else 384
            ),
        )
        for i, r in enumerate(sub)
    ]
    dev = model_device(model)
    m_dtype = model_compute_dtype(model)
    batches, stats, _, _ = build_step_batches_from_encoded(
        tokenizer,
        encoded,
        mode="protocol_pack_seq_norm",
        max_seq_len=160 if smoke else 384,
        pack_seq_len=384 if smoke else 1024,
        max_bins_per_micro_batch=2,
        device=dev,
        mask_dtype=m_dtype,
    )
    prev_impl = getattr(getattr(model, "config", None), "_attn_implementation", None)
    was_train = model.training
    model.eval()
    try:
        if getattr(model, "config", None) is not None:
            model.config._attn_implementation = "eager"
        out = forward_model_batch(model, batches[0], output_attentions=True)
        attns = getattr(out, "attentions", None) or ()
        max_leak = (
            max(cross_protocol_attention_leakage(a.float(), batches[0]["protocol_ids"]) for a in attns)
            if attns
            else 0.0
        )
    finally:
        if prev_impl is not None and getattr(model, "config", None) is not None:
            model.config._attn_implementation = prev_impl
        if was_train:
            model.train()

    return {
        "probe_protocols": len(sub),
        "probe_bins": stats.n_bins,
        "max_cross_protocol_attention_leakage": round(float(max_leak), 10),
        "zero_leakage_verified": float(max_leak) == 0.0,
    }


# ---------------------------------------------------------------------------
# Model Loading & Adaptive Precision / VRAM Sizing
# ---------------------------------------------------------------------------
def _is_hf_model_cached(model_name: str) -> bool:
    if not model_name or model_name == "tiny":
        return False
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    hub_dir = hf_home / "hub" / f"models--{model_name.replace('/', '--')}"
    return hub_dir.is_dir()


def _select_model_dtype() -> torch.dtype:
    if torch.cuda.is_available():
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    # Use bfloat16 on CPU for multi-billion-parameter HF models to halve host RAM footprint
    return torch.bfloat16


def load_frozen_base_cpu(
    model_name: str,
    *,
    smoke: bool = False,
    smoke_use_cached_hf: bool = False,
) -> tuple[torch.nn.Module, Any, str]:
    """Load frozen base LM on CPU (using cached HF weights when available or tiny LM for offline CI)."""
    use_tiny = model_name in ("tiny", "") or (smoke and not smoke_use_cached_hf)
    if use_tiny:
        from posttrain.tiny import build_tiny_lm

        m, tok = build_tiny_lm(seed=0, n_positions=1536)
        m.eval()
        return m, tok, "tiny"

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = _select_model_dtype()
    local_only = _is_hf_model_cached(model_name)
    tok = AutoTokenizer.from_pretrained(model_name, local_files_only=local_only)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    try:
        m = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, local_files_only=local_only)
    except TypeError:
        m = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, local_files_only=local_only)
    m.eval()
    return m, tok, model_name


def fresh_model_on_target(base_cpu: torch.nn.Module, *, use_cuda: bool) -> torch.nn.Module:
    cloned = copy.deepcopy(base_cpu)
    if use_cuda and torch.cuda.is_available():
        cloned = cloned.to("cuda")
    return cloned


# ---------------------------------------------------------------------------
# Per-Seed 3-Trained-Arm Execution (`Arm 2`, `Arm 3`, `Arm 4`)
# ---------------------------------------------------------------------------
def run_single_seed(
    seed: int,
    *,
    base_cpu: torch.nn.Module,
    tokenizer: Any,
    resolved_model_name: str,
    base_data: dict[str, Any],
    labbench_items: list[dict[str, Any]],
    labbench_guard: LabBenchEvalOnlyGuard,
    out_dir: Path,
    ckpt_root: Path,
    smoke: bool = False,
    sft_epochs: float = 2.0,
    dpo_epochs: float = 1.5,
    gdpo_steps: int = 24,
    prompts_per_step: int = 4,
    group_size: int = 4,
    lora_r: int = 16,
    lora_alpha: int = 32,
    gradient_checkpointing: bool = True,
    chunk_tokens: int = 256,
    n_bpb_eval: int = 60,
    eval_batch_size: int = 32,
    resume: bool = True,
    release_base_cpu_cb: Any = None,
) -> dict[str, Any]:
    seed_report_path = out_dir / f"seed_{seed}_report.json"
    seed_lock = out_dir / f"seed_{seed}.lock"
    if resume and seed_report_path.is_file():
        cached = json.loads(seed_report_path.read_text(encoding="utf-8"))
        if cached.get("status") == "COMPLETED":
            print(f"[Wave8] Resuming completed seed={seed} from {seed_report_path}", flush=True)
            return cached

    if not _try_acquire_lock(seed_lock):
        raise RuntimeError(f"Seed {seed} lock {seed_lock} is already held by another worker!")

    try:
        t_seed0 = time.time()
        use_cuda = torch.cuda.is_available()
        is_real_lm = resolved_model_name != "tiny"
        use_lora = is_real_lm
        use_grad_ckpt = bool(gradient_checkpointing and is_real_lm)

        # Adapt bin micro-batching to detected VRAM so both 16GB and 80GB GPUs run cleanly
        vram_gib = (
            float(torch.cuda.get_device_properties(0).total_memory) / (1024.0 ** 3)
            if use_cuda
            else 0.0
        )
        max_seq = 224 if smoke else 1280
        pack_seq = 320 if smoke else (2048 if vram_gib >= 20.0 or not use_cuda else 1536)
        ex_per_step = 4 if smoke else 16
        mbs = 2 if smoke else 4
        max_bins_mb = 1 if (smoke or (use_cuda and vram_gib < 24.0)) else 2

        seed_splits = materialize_seed_curriculum_splits(
            base_data, tokenizer, seed=seed, smoke=smoke, labbench_guard=labbench_guard
        )

        # ---------------- Arm 2: `text_only_packed_sft` ----------------
        print(f"\n=== [Seed {seed} | Arm 2: text_only_packed_sft] ===", flush=True)
        m_text = fresh_model_on_target(base_cpu, use_cuda=use_cuda)
        sft_text_out = train_multimodal_sft_packed(
            base_data["plain_sft_train"],
            mode="protocol_pack_seq_norm",
            epochs=(1.0 if smoke else sft_epochs),
            steps=(2 if smoke else None),
            examples_per_step=ex_per_step,
            micro_batch_size=mbs,
            max_bins_per_micro_batch=max_bins_mb,
            max_seq_len=max_seq,
            pack_seq_len=pack_seq,
            lr=1.5e-4,
            use_lora=use_lora,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            gradient_checkpointing=use_grad_ckpt,
            chunk_tokens=chunk_tokens,
            seed=seed,
            model=m_text,
            tokenizer=tokenizer,
            labbench_guard=labbench_guard,
            log_every=(1 if smoke else 30),
        )
        text_receipt = save_adapter_checkpoint(
            ckpt_root / f"arm2_text_only_packed_sft_seed{seed}.pt",
            sft_text_out["model"],
            step=sft_text_out["steps_completed"],
            extra={"arm": "text_only_packed_sft", "seed": seed},
        )
        ev_text = evaluate_all_3_conditions(
            sft_text_out["model"],
            tokenizer,
            smoke=smoke,
            n_bpb_per_task=n_bpb_eval,
            eval_batch_size=eval_batch_size,
            labbench_items=labbench_items,
        )
        arm2_payload = {
            "train": _strip_runtime_objects(sft_text_out),
            "adapter_receipt": text_receipt,
            "eval": ev_text,
        }
        del m_text, sft_text_out
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

        # ---------------- Arm 3: `mm_packed_sft` (50% Matched / 25% Distractor / 25% Plain) ----------------
        print(f"\n=== [Seed {seed} | Arm 3: mm_packed_sft] ===", flush=True)
        m_mm = fresh_model_on_target(base_cpu, use_cuda=use_cuda)
        if release_base_cpu_cb is not None:
            del base_cpu
            release_base_cpu_cb()
            gc.collect()
        sft_mm_out = train_multimodal_sft_packed(
            seed_splits["mm_sft_train"],
            mode="protocol_pack_seq_norm",
            epochs=(1.0 if smoke else sft_epochs),
            steps=(2 if smoke else None),
            examples_per_step=ex_per_step,
            micro_batch_size=mbs,
            max_bins_per_micro_batch=max_bins_mb,
            max_seq_len=max_seq,
            pack_seq_len=pack_seq,
            lr=1.5e-4,
            use_lora=use_lora,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            gradient_checkpointing=use_grad_ckpt,
            chunk_tokens=chunk_tokens,
            seed=seed,
            model=m_mm,
            tokenizer=tokenizer,
            labbench_guard=labbench_guard,
            log_every=(1 if smoke else 30),
        )
        leak_probe = verify_zero_cross_protocol_leakage_probe(
            sft_mm_out["model"], tokenizer, seed_splits["mm_sft_train"], smoke=smoke
        )
        mm_sft_receipt = save_adapter_checkpoint(
            ckpt_root / f"arm3_mm_packed_sft_seed{seed}.pt",
            sft_mm_out["model"],
            step=sft_mm_out["steps_completed"],
            extra={"arm": "mm_packed_sft", "seed": seed},
        )
        ev_mm_sft = evaluate_all_3_conditions(
            sft_mm_out["model"],
            tokenizer,
            smoke=smoke,
            n_bpb_per_task=n_bpb_eval,
            eval_batch_size=eval_batch_size,
            labbench_items=labbench_items,
        )
        arm3_payload = {
            "train": _strip_runtime_objects(sft_mm_out),
            "leakage_probe": leak_probe,
            "adapter_receipt": mm_sft_receipt,
            "eval": ev_mm_sft,
        }

        # Reuse `sft_mm_out["model"]` directly as `dpo_policy` + one frozen `sft_anchor_gpu` (zero redundant clone)
        dpo_policy = sft_mm_out.pop("model")
        del m_mm, sft_mm_out
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()
        sft_anchor_gpu = clone_frozen(dpo_policy)

        # ---------------- Arm 4: `mm_packed_sft_dpo_gdpo` ----------------
        print(f"\n=== [Seed {seed} | Arm 4 Stage 2: 4D-Packed Multimodal DPO] ===", flush=True)
        dpo_out = train_multimodal_dpo_packed(
            seed_splits["mm_dpo_train"],
            mode="protocol_pack_seq_norm",
            beta=0.35,
            average_logprobs=True,
            epochs=(1.0 if smoke else dpo_epochs),
            steps=(2 if smoke else None),
            pairs_per_step=(2 if smoke else 8),
            micro_batch_size=mbs,
            max_bins_per_micro_batch=max_bins_mb,
            max_seq_len=max_seq,
            pack_seq_len=pack_seq,
            lr=4e-5,
            gradient_checkpointing=use_grad_ckpt,
            chunk_tokens=chunk_tokens,
            seed=seed,
            model=dpo_policy,
            tokenizer=tokenizer,
            reference=sft_anchor_gpu,
            labbench_guard=labbench_guard,
            log_every=(1 if smoke else 15),
        )
        dpo_val_metrics = evaluate_multimodal_dpo_val(
            dpo_out["model"],
            sft_anchor_gpu,
            tokenizer,
            seed_splits["mm_dpo_val"],
            beta=0.35,
            average_logprobs=True,
            chunk_tokens=chunk_tokens,
            smoke=smoke,
        )
        dpo_receipt = save_adapter_checkpoint(
            ckpt_root / f"arm4_stage2_mm_packed_dpo_seed{seed}.pt",
            dpo_out["model"],
            step=dpo_out["steps_completed"],
            extra={"arm": "mm_packed_sft_dpo_gdpo", "stage": "dpo", "seed": seed},
        )
        dpo_train_clean = _strip_runtime_objects(dpo_out)
        gdpo_policy = dpo_out.pop("model")
        del dpo_policy, dpo_out
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

        print(f"\n=== [Seed {seed} | Arm 4 Stage 3: Multimodal Verifier GDPO] ===", flush=True)
        reward_fn = make_multimodal_gdpo_reward_fn(base_data["envs_train"])

        t_gdpo0 = time.perf_counter()
        gdpo_out = train_multimodal_gdpo(
            seed_splits["mm_gdpo_prompts"],
            reward_fn,
            kl_coef=0.02,
            kl_estimator="k3",
            token_level=False,
            advantage_mode="gdpo",
            gdpo_weights=MM_GDPO_WEIGHTS,
            group_size=(2 if smoke else group_size),
            prompts_per_step=(2 if smoke else prompts_per_step),
            batched_group=True,
            micro_batch_size=(1 if smoke else 2),
            max_new_tokens=(12 if smoke else 144),
            temperature=0.8,
            epochs=1,
            steps=(2 if smoke else gdpo_steps),
            lr=1.5e-5,
            gradient_checkpointing=use_grad_ckpt,
            chunk_tokens=chunk_tokens,
            seed=seed,
            model=gdpo_policy,
            tokenizer=tokenizer,
            reference=sft_anchor_gpu,
            sft_anchor=sft_anchor_gpu,
            labbench_guard=labbench_guard,
        )
        gdpo_wall = round(time.perf_counter() - t_gdpo0, 4)
        gdpo_logger = gdpo_out["logger"]
        if hasattr(gdpo_logger, "as_dicts"):
            gdpo_records = gdpo_logger.as_dicts()
        elif hasattr(gdpo_logger, "rows"):
            gdpo_records = [
                {
                    "step": r.step,
                    "loss": round(float(r.loss), 6),
                    "reward_mean": round(float(r.reward_mean), 6),
                    "gold_metric": round(float(r.gold_metric or 0.0), 6),
                    "kl_to_sft": round(float(r.kl_to_sft or 0.0), 6),
                    "zero_variance_group_fraction": round(float(r.zero_variance_group_fraction or 0.0), 4),
                    "status": getattr(r, "status", "ok"),
                }
                for r in gdpo_logger.rows
            ]
        else:
            gdpo_records = []
        if not smoke and gdpo_steps > 0 and not gdpo_records:
            raise RuntimeError("Multimodal GDPO finished with empty step telemetry despite gdpo_steps > 0")
        gdpo_receipt = save_adapter_checkpoint(
            ckpt_root / f"arm4_stage3_mm_gdpo_seed{seed}.pt",
            gdpo_out["model"],
            step=(2 if smoke else gdpo_steps),
            extra={"arm": "mm_packed_sft_dpo_gdpo", "stage": "gdpo", "seed": seed},
        )
        ev_arm4 = evaluate_all_3_conditions(
            gdpo_out["model"],
            tokenizer,
            smoke=smoke,
            n_bpb_per_task=n_bpb_eval,
            eval_batch_size=eval_batch_size,
            labbench_items=labbench_items,
        )

        arm4_payload = {
            "lineage": {
                "stage1_upstream": mm_sft_receipt["checkpoint_sha256"],
                "stage2_dpo": dpo_receipt["checkpoint_sha256"],
                "stage3_gdpo": gdpo_receipt["checkpoint_sha256"],
                "sft_anchor_unchanged": bool(gdpo_out["sft_anchor_unchanged"]),
                "dpo_reference_unchanged": bool(gdpo_out["reference_unchanged"]),
                "kl_anchor_violations": list(gdpo_out["kl_anchor_violations"]),
            },
            "dpo_train": dpo_train_clean,
            "dpo_val": dpo_val_metrics,
            "gdpo_train": {
                "steps_completed": (2 if smoke else gdpo_steps),
                "wall_time_sec": gdpo_wall,
                "final_loss": round(float(gdpo_out["final_loss"]), 6),
                "gradient_checkpointing": bool(gdpo_out.get("gradient_checkpointing", False)),
                "chunk_tokens": int(gdpo_out.get("chunk_tokens", chunk_tokens)),
                "gdpo_weights": MM_GDPO_WEIGHTS,
                "step_records_tail": gdpo_records[-5:],
            },
            "adapter_receipt": gdpo_receipt,
            "eval": ev_arm4,
        }

        del gdpo_policy, gdpo_out, sft_anchor_gpu
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

        report = {
            "seed": int(seed),
            "status": "COMPLETED",
            "model_name": resolved_model_name,
            "seed_wall_time_sec": round(time.time() - t_seed0, 2),
            "curriculum_stats": seed_splits["curriculum_stats"],
            "arms": {
                "text_only_packed_sft": arm2_payload,
                "mm_packed_sft": arm3_payload,
                "mm_packed_sft_dpo_gdpo": arm4_payload,
            },
            "hardware": collect_gpu_hardware_info(),
        }
        _atomic_write_json(seed_report_path, report)
        return report
    finally:
        _release_lock(seed_lock)


# ---------------------------------------------------------------------------
# Cross-Seed Aggregation & Markdown Summary Generation
# ---------------------------------------------------------------------------
def aggregate_wave8_summary(
    *,
    base_zero_shot: dict[str, Any],
    seed_reports: list[dict[str, Any]],
    base_data: dict[str, Any],
    resolved_model_name: str,
    smoke: bool,
    extra_zeroshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    arms_agg: dict[str, Any] = {}

    # Arm 1: `base_zero_shot` (deterministic greedy evaluation)
    b0_conds: dict[str, Any] = {}
    for cond in CONTEXT_CONDITIONS:
        c_ev = base_zero_shot["eval"]["by_condition"][cond]
        b0_conds[cond] = {
            "bioprobench_macro_4tasks": {"mean": c_ev["bioprobench_test"]["macro_reward_4tasks"], "std": 0.0},
            "r_mm_phys_err_gen": {"mean": c_ev["bioprobench_test"]["r_mm_phys_err_gen_mean"], "std": 0.0},
            "labbench_protocolqa_acc": {"mean": c_ev["labbench_transfer"]["protocolqa_accuracy"], "std": 0.0},
            "labbench_protocolqa_f1": {
                "mean": c_ev["labbench_transfer"]["families"]["ProtocolQA"]["f1"],
                "std": 0.0,
            },
            "labbench_macro_2families_acc": {
                "mean": c_ev["labbench_transfer"]["macro_accuracy_2families"],
                "std": 0.0,
            },
            "per_task_bioprobench": {
                t: {"mean": c_ev["bioprobench_test"]["tasks"][t]["reward_mean"], "std": 0.0}
                for t in ("pqa", "ord", "err", "gen")
            },
        }
    arms_agg["base_zero_shot"] = {
        "n_seeds": 1,
        "by_condition": b0_conds,
        "context_sensitivity": {
            k: {"mean": v, "std": 0.0} for k, v in base_zero_shot["eval"]["context_sensitivity"].items()
        },
    }

    # Arms 2, 3, 4 across seeds
    for arm_name in ("text_only_packed_sft", "mm_packed_sft", "mm_packed_sft_dpo_gdpo"):
        cond_summary: dict[str, Any] = {}
        for cond in CONTEXT_CONDITIONS:
            bpb_macros = [
                r["arms"][arm_name]["eval"]["by_condition"][cond]["bioprobench_test"]["macro_reward_4tasks"]
                for r in seed_reports
            ]
            phys_means = [
                r["arms"][arm_name]["eval"]["by_condition"][cond]["bioprobench_test"]["r_mm_phys_err_gen_mean"]
                for r in seed_reports
            ]
            pqa_accs = [
                r["arms"][arm_name]["eval"]["by_condition"][cond]["labbench_transfer"]["protocolqa_accuracy"]
                for r in seed_reports
            ]
            pqa_f1s = [
                r["arms"][arm_name]["eval"]["by_condition"][cond]["labbench_transfer"]["families"]["ProtocolQA"]["f1"]
                for r in seed_reports
            ]
            lb_macros = [
                r["arms"][arm_name]["eval"]["by_condition"][cond]["labbench_transfer"]["macro_accuracy_2families"]
                for r in seed_reports
            ]
            per_t = {
                t: _mean_std([
                    r["arms"][arm_name]["eval"]["by_condition"][cond]["bioprobench_test"]["tasks"][t]["reward_mean"]
                    for r in seed_reports
                ])
                for t in ("pqa", "ord", "err", "gen")
            }
            cond_summary[cond] = {
                "bioprobench_macro_4tasks": _mean_std(bpb_macros),
                "r_mm_phys_err_gen": _mean_std(phys_means),
                "labbench_protocolqa_acc": _mean_std(pqa_accs),
                "labbench_protocolqa_f1": _mean_std(pqa_f1s),
                "labbench_macro_2families_acc": _mean_std(lb_macros),
                "per_task_bioprobench": per_t,
            }

        sens_keys = (
            "protocolqa_delta_matched_vs_plain",
            "protocolqa_delta_distractor_vs_plain",
            "bioprobench_delta_matched_vs_plain",
            "bioprobench_delta_distractor_vs_plain",
        )
        sens_agg = {
            k: _mean_std([r["arms"][arm_name]["eval"]["context_sensitivity"][k] for r in seed_reports])
            for k in sens_keys
        }

        arm_entry: dict[str, Any] = {
            "n_seeds": len(seed_reports),
            "by_condition": cond_summary,
            "context_sensitivity": sens_agg,
        }
        if arm_name in ("text_only_packed_sft", "mm_packed_sft"):
            arm_entry["packing_efficiency"] = {
                "active_tokens_per_sec": _mean_std(
                    [r["arms"][arm_name]["train"]["active_tokens_per_sec"] for r in seed_reports]
                ),
                "pad_waste_pct": _mean_std(
                    [r["arms"][arm_name]["train"]["packing_stats"]["pad_waste_pct"] for r in seed_reports]
                ),
                "mean_protocols_per_bin": _mean_std(
                    [r["arms"][arm_name]["train"]["packing_stats"]["mean_protocols_per_bin"] for r in seed_reports]
                ),
            }
            if arm_name == "mm_packed_sft":
                arm_entry["zero_cross_protocol_leakage_all_seeds"] = all(
                    r["arms"]["mm_packed_sft"]["leakage_probe"]["zero_leakage_verified"] for r in seed_reports
                )
        else:
            arm_entry["dpo_val_preference_accuracy"] = _mean_std(
                [r["arms"][arm_name]["dpo_val"]["preference_accuracy"] for r in seed_reports]
            )
            arm_entry["dpo_val_reward_margin"] = _mean_std(
                [r["arms"][arm_name]["dpo_val"]["reward_margin_beta"] for r in seed_reports]
            )
            arm_entry["dpo_kl_k3_to_mm_sft"] = _mean_std(
                [r["arms"][arm_name]["dpo_val"]["kl_k3_to_mm_sft"] for r in seed_reports]
            )
            arm_entry["all_sft_anchors_frozen"] = all(
                r["arms"][arm_name]["lineage"]["sft_anchor_unchanged"] for r in seed_reports
            )
        arms_agg[arm_name] = arm_entry

    return {
        "study": "wave8_multimodal_packed_posttrain",
        "status": "SMOKE_COMPLETED" if smoke else "COMPLETED",
        "model_name": resolved_model_name,
        "seeds": [r["seed"] for r in seed_reports],
        "split_signature": base_data["split_signature"],
        "labbench_eval_only_verified": True,
        "labbench_guard_receipts": base_data["labbench_guard_receipts"],
        "data_counts": base_data["counts"],
        "arms": arms_agg,
        "extra_zeroshot_comparisons": extra_zeroshot or {},
        "hardware": seed_reports[-1]["hardware"] if seed_reports else collect_gpu_hardware_info(),
        "run_meta": build_run_meta(
            reward_version="v3",
            data_files=[
                REPO_ROOT / "data" / "bioprobench" / "PQA_train.json",
                REPO_ROOT / "data" / "bioprobench" / "ORD_train.json",
                REPO_ROOT / "data" / "bioprobench" / "ERR_train.json",
                REPO_ROOT / "data" / "bioprobench" / "GEN_train.json",
                REPO_ROOT / "data" / "bioprobench" / "PQA_test.json",
                REPO_ROOT / "data" / "bioprobench" / "ORD_test.json",
                REPO_ROOT / "data" / "bioprobench" / "ERR_test.json",
                REPO_ROOT / "data" / "bioprobench" / "GEN_test.json",
                REPO_ROOT / "data" / "labbench" / "protocolqa-v1-public.jsonl",
                REPO_ROOT / "data" / "labbench" / "cloningscenarios-v1-public.jsonl",
            ],
        ),
    }


def render_summary_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Wave 8 Multimodal `[molecules]+[physics]` 4D Protocol-Packed `SFT -> DPO -> GDPO` Summary",
        "",
        f"- **Model**: `{summary['model_name']}` | **Seeds**: `{summary['seeds']}` | **Status**: `{summary['status']}`",
        f"- **Hardware**: `{summary['hardware'].get('primary_gpu', 'cpu')}` (`{summary['hardware'].get('primary_vram_gib', 0.0)} GiB`)",
        f"- **Zero-Leakage Guards**: `SplitGuard={summary['split_signature']}`, `LAB-Bench eval_only={summary['labbench_eval_only_verified']}` (`0` train/test or LAB-Bench overlap)",
        "",
        "## 1. Held-Out `LAB-Bench ProtocolQA` (`eval_only=True`) Across Context Conditions",
        "",
        "| Controlled Arm | `Plain` Acc | `Matched [molecules]+[physics]` Acc | `Distractor` Acc | `Matched - Plain` | `Distractor - Plain` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm in CONTROLLED_ARMS:
        a = summary["arms"][arm]
        c_p = a["by_condition"]["plain"]["labbench_protocolqa_acc"]
        c_m = a["by_condition"]["matched"]["labbench_protocolqa_acc"]
        c_d = a["by_condition"]["distractor"]["labbench_protocolqa_acc"]
        dm = a["context_sensitivity"]["protocolqa_delta_matched_vs_plain"]
        dd = a["context_sensitivity"]["protocolqa_delta_distractor_vs_plain"]
        lines.append(
            f"| `{arm}` | `{c_p['mean']:.4f} +- {c_p['std']:.4f}` | "
            f"`{c_m['mean']:.4f} +- {c_m['std']:.4f}` | `{c_d['mean']:.4f} +- {c_d['std']:.4f}` | "
            f"`{dm['mean']:+.4f}` | `{dd['mean']:+.4f}` |"
        )

    lines.extend([
        "",
        "## 2. Held-Out `BioProBench` 4-Task Macro (`PQA + ORD + ERR + GEN`) & `r_mm_phys` Compliance",
        "",
        "| Controlled Arm | `Plain` Macro | `Matched` Macro | `Distractor` Macro | `Matched r_mm_phys (ERR+GEN)` |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    for arm in CONTROLLED_ARMS:
        a = summary["arms"][arm]
        b_p = a["by_condition"]["plain"]["bioprobench_macro_4tasks"]
        b_m = a["by_condition"]["matched"]["bioprobench_macro_4tasks"]
        b_d = a["by_condition"]["distractor"]["bioprobench_macro_4tasks"]
        ph_m = a["by_condition"]["matched"]["r_mm_phys_err_gen"]
        lines.append(
            f"| `{arm}` | `{b_p['mean']:.4f} +- {b_p['std']:.4f}` | "
            f"`{b_m['mean']:.4f} +- {b_m['std']:.4f}` | `{b_d['mean']:.4f} +- {b_d['std']:.4f}` | "
            f"`{ph_m['mean']:.4f} +- {ph_m['std']:.4f}` |"
        )
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Wave 8 Multimodal 4D-Packed SFT -> DPO -> GDPO GPU Runner.")
    p.add_argument("--model-name", type=str, default="Qwen/Qwen3-1.7B")
    p.add_argument("--compare-zeroshot-models", nargs="*", default=[])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--sft-epochs", type=float, default=2.0)
    p.add_argument("--dpo-epochs", type=float, default=1.5)
    p.add_argument("--gdpo-steps", type=int, default=24)
    p.add_argument("--prompts-per-step", type=int, default=4)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--max-per-task-train", type=int, default=200)
    p.add_argument("--eval-n-per-task", type=int, default=60)
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--logprob-chunk-tokens", type=int, default=256)
    p.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable non-reentrant activation checkpointing on multi-billion-parameter LoRA runs.",
    )
    p.add_argument(
        "--benchmark-memory-json",
        type=Path,
        default=None,
        help="Optional path to write deterministic dense vs chunked_selective_logprobs memory/latency receipt.",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "results" / "multimodal_packed",
    )
    p.add_argument(
        "--checkpoint-root",
        type=Path,
        default=REPO_ROOT / "outputs" / "multimodal_packed_checkpoints",
    )
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--smoke", action="store_true", help="Fast end-to-end verification pass.")
    p.add_argument(
        "--smoke-tiny-only",
        action="store_true",
        help="Force synthetic tiny LM in --smoke even when HF cache is present.",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    smoke = bool(args.smoke)
    resume = (not args.no_resume) and (not smoke)
    out_dir = args.out_dir if not smoke else (args.out_dir / "smoke")
    ckpt_root = args.checkpoint_root if not smoke else (args.checkpoint_root / "smoke")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        env_threads = int(os.environ.get("OMP_NUM_THREADS") or (os.cpu_count() or 4))
        torch.set_num_threads(min(16, max(1, env_threads)))

    mem_bench: dict[str, Any] | None = None
    if args.benchmark_memory_json is not None:
        bench_dev = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[Wave8] Running deterministic Before vs After logit-memory benchmark on {bench_dev}...", flush=True)
        mem_bench = benchmark_chunked_vs_dense_logprobs(
            batch_size=2,
            seq_len=1536,
            hidden_size=2048,
            vocab_size=151936,
            completion_tokens_per_seq=192,
            chunk_tokens=args.logprob_chunk_tokens,
            dtype_name="bfloat16",
            device=bench_dev,
            seed=0,
        )
        _atomic_write_json(args.benchmark_memory_json, mem_bench)

    audit_snapshot = run_bioenvs_audit_snapshot(n=200)
    if not audit_snapshot["passed"]:
        raise RuntimeError(f"bioenvs.audit threshold violations: {audit_snapshot['threshold_violations']}")
    _atomic_write_json(out_dir / "bioenvs_audit.json", audit_snapshot)

    smoke_use_cached_hf = smoke and (not args.smoke_tiny_only) and _is_hf_model_cached(args.model_name)
    base_cpu, tokenizer, resolved_model = load_frozen_base_cpu(
        args.model_name,
        smoke=smoke,
        smoke_use_cached_hf=smoke_use_cached_hf,
    )
    print(
        f"[Wave8] Loaded model={resolved_model!r} (smoke={smoke}, cached_hf={smoke_use_cached_hf}, "
        f"cuda={torch.cuda.is_available()})",
        flush=True,
    )

    labbench_guard = LabBenchEvalOnlyGuard()
    base_data = build_wave8_datasets(
        tokenizer,
        smoke=smoke,
        max_per_task_train=args.max_per_task_train,
        labbench_guard=labbench_guard,
    )
    labbench_items = load_labbench_eval_only_items(smoke=smoke, seed=0)

    # ---------------- Arm 1: `base_zero_shot` ----------------
    base_zs_path = out_dir / "base_zero_shot.json"
    if resume and base_zs_path.is_file():
        base_zero_shot = json.loads(base_zs_path.read_text(encoding="utf-8"))
        print(f"[Wave8] Resuming cached Arm 1 (`base_zero_shot`) from {base_zs_path}", flush=True)
    else:
        print("\n=== [Arm 1: base_zero_shot across plain / matched / distractor] ===", flush=True)
        m_zs = fresh_model_on_target(base_cpu, use_cuda=torch.cuda.is_available())
        zs_eval = evaluate_all_3_conditions(
            m_zs,
            tokenizer,
            smoke=smoke,
            n_bpb_per_task=args.eval_n_per_task,
            eval_batch_size=args.eval_batch_size,
            labbench_items=labbench_items,
        )
        base_zero_shot = {
            "arm": "base_zero_shot",
            "model_name": resolved_model,
            "eval": zs_eval,
        }
        _atomic_write_json(base_zs_path, base_zero_shot)
        del m_zs
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Optional multi-scale zero-shot comparison (e.g., `Qwen/Qwen3-4B` or `Qwen/Qwen3-8B`)
    extra_zeroshot: dict[str, Any] = {}
    if not smoke:
        for cmp_name in args.compare_zeroshot_models:
            if not _is_hf_model_cached(cmp_name):
                print(f"[Wave8] Skipping uncached comparison model {cmp_name!r}", flush=True)
                continue
            slug = cmp_name.replace("/", "__")
            cmp_path = out_dir / f"zeroshot_{slug}.json"
            if resume and cmp_path.is_file():
                extra_zeroshot[cmp_name] = json.loads(cmp_path.read_text(encoding="utf-8"))
                continue
            print(f"\n=== [Zero-Shot Comparison: {cmp_name}] ===", flush=True)
            m_cmp_cpu, tok_cmp, _ = load_frozen_base_cpu(cmp_name, smoke=False)
            m_cmp = fresh_model_on_target(m_cmp_cpu, use_cuda=torch.cuda.is_available())
            cmp_ev = evaluate_all_3_conditions(
                m_cmp,
                tok_cmp,
                smoke=False,
                n_bpb_per_task=args.eval_n_per_task,
                eval_batch_size=max(8, args.eval_batch_size // 2),
                labbench_items=labbench_items,
            )
            extra_zeroshot[cmp_name] = {"model_name": cmp_name, "eval": cmp_ev}
            _atomic_write_json(cmp_path, extra_zeroshot[cmp_name])
            del m_cmp, m_cmp_cpu
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    seeds_to_run = [args.seeds[0]] if smoke else list(args.seeds)
    base_cpu_holder: list[torch.nn.Module | None] = [base_cpu]
    del base_cpu
    seed_reports: list[dict[str, Any]] = []
    for s_idx, seed in enumerate(seeds_to_run):
        is_last_seed = s_idx == (len(seeds_to_run) - 1)

        def _release_final_base() -> None:
            base_cpu_holder[0] = None

        assert base_cpu_holder[0] is not None
        rep = run_single_seed(
            seed,
            base_cpu=base_cpu_holder[0],
            tokenizer=tokenizer,
            resolved_model_name=resolved_model,
            base_data=base_data,
            labbench_items=labbench_items,
            labbench_guard=labbench_guard,
            out_dir=out_dir,
            ckpt_root=ckpt_root,
            smoke=smoke,
            sft_epochs=args.sft_epochs,
            dpo_epochs=args.dpo_epochs,
            gdpo_steps=args.gdpo_steps,
            prompts_per_step=args.prompts_per_step,
            group_size=args.group_size,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            gradient_checkpointing=bool(args.gradient_checkpointing),
            chunk_tokens=int(args.logprob_chunk_tokens),
            n_bpb_eval=args.eval_n_per_task,
            eval_batch_size=args.eval_batch_size,
            resume=resume,
            release_base_cpu_cb=(_release_final_base if is_last_seed else None),
        )
        seed_reports.append(rep)

    summary = aggregate_wave8_summary(
        base_zero_shot=base_zero_shot,
        seed_reports=seed_reports,
        base_data=base_data,
        resolved_model_name=resolved_model,
        smoke=smoke,
        extra_zeroshot=extra_zeroshot,
    )
    if mem_bench is not None:
        summary["logit_memory_benchmark"] = mem_bench
    _atomic_write_json(out_dir / "summary.json", summary)
    (out_dir / "summary.md").write_text(render_summary_markdown(summary), encoding="utf-8")
    print(f"\n[Wave8] Completed! Summary written to {out_dir / 'summary.json'}", flush=True)
    return summary


if __name__ == "__main__":
    main()
