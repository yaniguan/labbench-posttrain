"""LabDojo SFT then multi-turn GRPO on a Hugging Face chat model, with replay-verified rewards.

Entry point: `scripts/train_labdojo_gpu.py`. The same code path runs the GPU job
(Qwen3-1.7B / Qwen3-8B with LoRA) and the CPU smoke (`--tiny`, a random tiny GPT-2).

Stages, per training seed:
  1. SFT on verified LabDojo reference demonstrations from dev-split episode seeds.
  2. GRPO with multi-turn on-policy rollouts: for each (task, dev seed) the current
     policy plays the whole episode turn by turn, the episode is sealed, and the
     reward is LabDojo's `verify_reward` after full replay (0 if replay rejects it).
  3. Held-out evaluation on public-split episode seeds, which are disjoint from the
     dev seeds, before SFT, after SFT and after GRPO. Greedy decoding.

Reported per evaluation: strict pass (replay-verified), parse failures, and
rejected records. A tamper check edits sealed evaluation records and counts how
many the replay verifier rejects.

LabDojo stays an external dependency (PolyForm Noncommercial 1.0.0); nothing from
it is copied here. Importing this module does not import LabDojo.
"""
from __future__ import annotations

import contextlib
import copy
import json
import math
import platform
import random
import resource
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from posttrain import labdojo_bridge as lb

THINK_OPEN, THINK_CLOSE = "<think>", "</think>"


# ---------------------------------------------------------------- profiling helpers


class NvidiaSmiSampler:
    """Samples GPU utilization and memory with nvidia-smi in a background thread."""

    def __init__(self, interval_s: float = 1.0, index: int = 0) -> None:
        self.interval_s, self.index = interval_s, index
        self.samples: list[dict[str, float]] = []
        self.available = shutil.which("nvidia-smi") is not None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._t0 = time.perf_counter()

    def _query(self) -> dict[str, float] | None:
        try:
            out = subprocess.run(
                ["nvidia-smi", f"--id={self.index}", "--query-gpu=utilization.gpu,memory.used",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
            )
            util, mem = (float(x) for x in out.stdout.strip().split(",")[:2])
        except Exception:
            return None
        return {"t_s": round(time.perf_counter() - self._t0, 3), "utilization_pct": util, "memory_used_mib": mem}

    def _loop(self) -> None:
        while not self._stop.is_set():
            s = self._query()
            if s is not None:
                self.samples.append(s)
            self._stop.wait(self.interval_s)

    def start(self) -> "NvidiaSmiSampler":
        if self.available:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def stop(self, out_path: Path | None = None) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
        if out_path is not None:
            with open(out_path, "w", encoding="utf-8") as f:
                for s in self.samples:
                    f.write(json.dumps(s) + "\n")
        if not self.samples:
            return {"nvidia_smi_available": self.available, "samples": 0,
                    "utilization_mean_pct": None, "utilization_max_pct": None, "memory_used_max_mib": None}
        utils = [s["utilization_pct"] for s in self.samples]
        return {
            "nvidia_smi_available": True,
            "samples": len(self.samples),
            "interval_s": self.interval_s,
            "utilization_mean_pct": round(sum(utils) / len(utils), 2),
            "utilization_max_pct": max(utils),
            "memory_used_max_mib": max(s["memory_used_mib"] for s in self.samples),
        }


class PhaseProfiler:
    """Per-step wall time, time per phase, throughput, memory, and a torch profiler trace."""

    def __init__(self, out_dir: Path, name: str, trace_steps: tuple[int, int] = (0, 2), *,
                 trace: bool = True, slice_tokens: int | None = None) -> None:
        """trace=False keeps the per-step timing but writes no torch profiler trace.

        slice_tokens stops the trace after that many tokens generated inside the traced
        step, so a GRPO step with many multi-turn rollouts gives a small trace and a
        cheap key_averages() call. Memory profiling is off: it multiplies the event count.
        """
        self.dir = Path(out_dir) / "profile" / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.name = name
        self.rows: list[dict[str, Any]] = []
        self.trace_steps = trace_steps
        self.trace = trace
        self.slice_tokens = slice_tokens
        self.slice_count = 0
        self.slice_stopped = False
        self.prof = None
        self._f = open(self.dir / "steps.jsonl", "w", encoding="utf-8")

    def start(self) -> None:
        step = len(self.rows)
        if self.trace and step == self.trace_steps[0] and self.prof is None:
            acts = [torch.profiler.ProfilerActivity.CPU]
            if torch.cuda.is_available():
                acts.append(torch.profiler.ProfilerActivity.CUDA)
            self.prof = torch.profiler.profile(activities=acts, record_shapes=False, profile_memory=False)
            self.prof.__enter__()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.t0 = self.tl = time.perf_counter()
        self.parts: dict[str, float] = {}

    def mark(self, phase: str) -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        now = time.perf_counter()
        self.parts[phase] = round(self.parts.get(phase, 0.0) + now - self.tl, 5)
        self.tl = now

    def end(self, n_items: float, **extra: Any) -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.perf_counter() - self.t0
        row = {"step": len(self.rows), "step_time_s": round(dt, 5), "items": n_items,
               "items_per_s": round(n_items / dt, 3) if dt > 0 else None, "breakdown_s": dict(self.parts), **extra}
        if torch.cuda.is_available():
            row["gpu_mem_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
        self.rows.append(row)
        self._f.write(json.dumps(row) + "\n")
        self._f.flush()
        if self.prof is not None:
            self.prof.step()
            if len(self.rows) > self.trace_steps[1]:
                self._finish_trace()

    def note_generated_tokens(self, n: int) -> None:
        """Count tokens produced while the trace is recording; end a sliced trace at the limit."""
        if self.prof is None or self.slice_tokens is None or self.slice_stopped:
            return
        self.slice_count += int(n)
        if self.slice_count >= self.slice_tokens:
            self.slice_stopped = True
            self._finish_trace()

    def _finish_trace(self) -> None:
        if self.prof is None:
            return
        self.prof.__exit__(None, None, None)
        self.prof.export_chrome_trace(str(self.dir / "trace.json"))
        (self.dir / "top_ops.txt").write_text(
            self.prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=25), encoding="utf-8")
        self.prof = None
        self.trace_steps = (10**9, 10**9)

    def close(self) -> dict[str, Any]:
        self._finish_trace()
        self._f.close()
        rows = self.rows[1:] if len(self.rows) > 1 else self.rows
        phases = sorted({k for r in rows for k in r["breakdown_s"]})
        summary: dict[str, Any] = {
            "name": self.name,
            "steps": len(self.rows),
            "steps_excluded_as_warmup": 1 if len(self.rows) > 1 else 0,
            "mean_step_time_s": round(sum(r["step_time_s"] for r in rows) / len(rows), 5) if rows else None,
            "mean_items_per_s": round(sum(r["items_per_s"] or 0 for r in rows) / len(rows), 3) if rows else None,
            "mean_breakdown_s": {k: round(sum(r["breakdown_s"].get(k, 0.0) for r in rows) / len(rows), 5)
                                 for k in phases} if rows else {},
            "cpu_peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
            "gpu_mem_peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else None,
            "gpu_mem_peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 3) if torch.cuda.is_available() else None,
            "trace": "trace.json" if (self.dir / "trace.json").is_file() else None,
        }
        (self.dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        return summary


# ---------------------------------------------------------------- chat rendering and models


def render_chat(
    tokenizer,
    messages: list[dict],
    add_generation_prompt: bool = True,
    *,
    enable_thinking: bool = False,
) -> str:
    """Tokenizer chat template when the model has one, else the bridge's plain layout."""
    if getattr(tokenizer, "chat_template", None):
        kwargs: dict[str, Any] = {}
        template = tokenizer.chat_template if isinstance(tokenizer.chat_template, str) else ""
        if "enable_thinking" in template:
            kwargs["enable_thinking"] = bool(enable_thinking)
        return tokenizer.apply_chat_template(messages, tokenize=False,
                                             add_generation_prompt=add_generation_prompt, **kwargs)
    return lb.render_chat(messages, add_generation_prompt)


def strip_thinking(text: str) -> str:
    """Drop a leading <think>...</think> block, which reasoning chat models may emit."""
    t = (text or "").strip()
    if t.startswith(THINK_OPEN) and THINK_CLOSE in t:
        t = t.split(THINK_CLOSE, 1)[1].strip()
    return t


def dtype_kwargs(torch_dtype: torch.dtype, transformers_version: str | None = None) -> dict[str, torch.dtype]:
    """`from_pretrained` dtype keyword: `dtype=` on transformers >= 4.56, `torch_dtype=` before that."""
    from packaging.version import Version

    if transformers_version is None:
        import transformers

        transformers_version = transformers.__version__
    key = "dtype" if Version(transformers_version) >= Version("4.56") else "torch_dtype"
    return {key: torch_dtype}


def load_policy(model_name: str | None, *, tiny: bool, lora: bool, lora_r: int, lora_alpha: int,
                device: str, dtype: str, seed: int, tiny_positions: int = 8192):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(seed)
    if tiny:
        from posttrain.tiny import build_tiny_lm

        model, tokenizer = build_tiny_lm(seed=seed, n_positions=tiny_positions)
        name = "tiny-random-gpt2"
    else:
        if not model_name:
            raise ValueError("--model is required unless --tiny is set")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        torch_dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]
        model = AutoModelForCausalLM.from_pretrained(model_name, **dtype_kwargs(torch_dtype))
        name = model_name
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if lora:
        from posttrain.batching import maybe_lora

        model = maybe_lora(model, True, r=lora_r, lora_alpha=lora_alpha)
    model.to(device)
    return model, tokenizer, name


def _stop_ids(model, tokenizer) -> list[int]:
    ids = set()
    for src in (getattr(model, "generation_config", None), tokenizer):
        eos = getattr(src, "eos_token_id", None)
        if isinstance(eos, int):
            ids.add(eos)
        elif isinstance(eos, (list, tuple)):
            ids.update(int(x) for x in eos)
    return sorted(ids)


# ---------------------------------------------------------------- rollouts


@dataclass
class Turn:
    prompt_ids: list[int]
    completion_ids: list[int]
    text: str
    parsed: bool
    truncated_prompt: bool = False


VALID_REWARD_MODES = ("strict", "graded")


@dataclass
class Rollout:
    task: str
    seed: int
    turns: list[Turn] = field(default_factory=list)
    record: dict | None = None
    spec: Any = None
    reward: float = 0.0
    score: float = 0.0
    verified: bool = False
    strict_pass: bool = False
    parse_failures: int = 0
    reject_reason: str | None = None
    status: str | None = None
    report: dict | None = None
    messages: list[dict] = field(default_factory=list)
    generated_tokens: int = 0
    prompt_tokens: int = 0


def classify_episode_failure(ro: Rollout) -> str:
    """Classify why a LabDojo episode failed from its replay-verified report (#105)."""
    if ro.strict_pass:
        return "pass"
    if not ro.verified:
        return "replay_rejected"
    if ro.status != "submitted":
        return "parse_failure" if ro.parse_failures > 0 else "missing_submission"
    details = (ro.report or {}).get("details") or {}
    if ro.task == "colorimeter":
        if details.get("evidence_complete") is False:
            return "missing_steps_or_evidence"
        return "wrong_computed_value"
    if ro.task == "queue":
        if details.get("inspected_first") is False:
            return "wrong_action_order"
        if details.get("complete") is False:
            return "missing_steps"
        if details.get("calibration") is False:
            return "wrong_calibration"
        if details.get("on_time") is False:
            return "missed_deadline_or_order"
        if details.get("answer") is False:
            return "wrong_computed_value"
    if details.get("evidence") is False or details.get("evidence_complete") is False:
        return "missing_steps_or_evidence"
    if details.get("format_ok") is False:
        return "wrong_format"
    if details.get("choice_ok") is False:
        return "wrong_choice"
    return "failed_other"


def serialize_rollout(ro: Rollout) -> dict[str, Any]:
    """Serialize per-episode transcript, turns, and grader details (without token IDs) (#104/#105)."""
    return {
        "task": ro.task,
        "seed": ro.seed,
        "verified": ro.verified,
        "strict_pass": ro.strict_pass,
        "reward": round(float(ro.reward), 6),
        "score": round(float(ro.score), 6),
        "status": ro.status,
        "failure_mode": classify_episode_failure(ro),
        "parse_failures": ro.parse_failures,
        "reject_reason": ro.reject_reason,
        "generated_tokens": ro.generated_tokens,
        "prompt_tokens": ro.prompt_tokens,
        "report": ro.report,
        "messages": ro.messages,
        "turns": [
            {
                "text": t.text,
                "parsed": t.parsed,
                "truncated_prompt": t.truncated_prompt,
                "prompt_tokens": len(t.prompt_ids),
                "completion_tokens": len(t.completion_ids),
            }
            for t in ro.turns
        ],
    }


def save_eval_artifacts(out_dir: Path, stage_name: str, rollouts: list[Rollout]) -> dict[str, str]:
    """Persist per-episode rollouts/transcripts and sealed LabDojo records for an evaluation stage (#104/#105)."""
    stage_dir = Path(out_dir) / "eval" / stage_name
    stage_dir.mkdir(parents=True, exist_ok=True)
    ep_path = stage_dir / "episodes.jsonl"
    rec_path = stage_dir / "records.jsonl"
    with open(ep_path, "w", encoding="utf-8") as ef:
        for r in rollouts:
            ef.write(json.dumps(serialize_rollout(r), ensure_ascii=False) + "\n")
    with open(rec_path, "w", encoding="utf-8") as rf:
        for r in rollouts:
            rf.write(json.dumps({"task": r.task, "seed": r.seed, "record": r.record}, ensure_ascii=False) + "\n")
    return {
        "episodes_jsonl": str(ep_path.relative_to(out_dir)),
        "records_jsonl": str(rec_path.relative_to(out_dir)),
    }


class _TraceSliceCriteria:
    """generate() stopping criterion that ends a sliced profiler trace; never stops generation."""

    def __init__(self, timer: "PhaseProfiler") -> None:
        self.timer = timer
        self.seen = 0

    def __call__(self, input_ids, scores, **kwargs):
        self.seen += 1
        self.timer.note_generated_tokens(1)
        return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)


@torch.no_grad()
def generate_turn(model, tokenizer, prompt_ids: list[int], *, max_new_tokens: int, sample: bool,
                  temperature: float, top_p: float, timer: "PhaseProfiler | None" = None) -> list[int]:
    device = next(model.parameters()).device
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    was_training = model.training
    model.eval()
    # use_cache explicitly: gradient checkpointing turns the KV cache off in the model config.
    kwargs: dict[str, Any] = {"max_new_tokens": max_new_tokens, "pad_token_id": tokenizer.pad_token_id,
                              "eos_token_id": _stop_ids(model, tokenizer) or None, "use_cache": True}
    if sample:
        kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
    else:
        kwargs.update(do_sample=False)
    if timer is not None and timer.slice_tokens is not None and timer.prof is not None:
        from transformers import StoppingCriteriaList

        kwargs["stopping_criteria"] = StoppingCriteriaList([_TraceSliceCriteria(timer)])
    out = model.generate(ids, attention_mask=torch.ones_like(ids), **kwargs)
    if was_training:
        model.train()
    new = out[0, ids.shape[1]:].tolist()
    if timer is not None and "stopping_criteria" not in kwargs:
        # Fallback when the per-token criterion was not installed: count the whole turn.
        timer.note_generated_tokens(len(new))
    return new


def rollout_episode(model, tokenizer, task: str, seed: int, scorer: "lb.LabDojoVerifiedReward", *,
                    max_turns: int, max_new_tokens: int, max_context: int, sample: bool,
                    temperature: float = 1.0, top_p: float = 1.0, timer: PhaseProfiler | None = None,
                    reward_mode: str = "strict", enable_thinking: bool = False) -> Rollout:
    """Play one full episode with the current policy, seal it, and score it only through replay."""
    if reward_mode not in VALID_REWARD_MODES:
        raise ValueError(f"unknown reward_mode {reward_mode!r}; expected one of {VALID_REWARD_MODES}")
    ep = lb.LabDojoTextEpisode(task, seed, max_turns=max_turns)
    ro = Rollout(task, seed, spec=ep.spec)
    stop = set(_stop_ids(model, tokenizer))
    try:
        while not ep.done:
            text = render_chat(tokenizer, ep.messages, True, enable_thinking=enable_thinking)
            prompt_ids = tokenizer.encode(text, add_special_tokens=False)
            budget = max_context - max_new_tokens
            truncated = len(prompt_ids) > budget
            if truncated:
                prompt_ids = prompt_ids[-budget:]
            if timer:
                timer.mark("rollout_prompt")
            gen = generate_turn(model, tokenizer, prompt_ids, max_new_tokens=max_new_tokens, sample=sample,
                                temperature=temperature, top_p=top_p, timer=timer)
            if timer:
                timer.mark("rollout_generate")
            reply = tokenizer.decode([t for t in gen if t not in stop], skip_special_tokens=True)
            decision_text = strip_thinking(reply)
            parsed = lb.parse_decision(decision_text) is not None
            ep.step_text(decision_text)
            if timer:
                timer.mark("rollout_env_step")
            ro.turns.append(Turn(prompt_ids, gen, reply, parsed, truncated))
            ro.generated_tokens += len(gen)
            ro.prompt_tokens += len(prompt_ids)
        ro.messages = [dict(m) for m in ep.messages]
        ro.record = ep.finish()
        ro.report = ro.record.get("report") if isinstance(ro.record, dict) else None
    finally:
        ep.close()
    ro.parse_failures = ep.parse_failures
    before = scorer.counts["rejected"]
    grade = scorer.score_record(ro.record, ep.spec)
    if timer:
        timer.mark("reward_replay_verify")
    if grade is None:
        ro.verified = False
        ro.reject_reason = "rejected" if scorer.counts["rejected"] > before else "unknown"
        ro.reward = 0.0
        ro.score = 0.0
    else:
        ro.verified = True
        ro.strict_pass = bool(grade["strict_pass"])
        ro.status = grade.get("status")
        ro.score = float(grade.get("score", grade["reward"]))
        ro.reward = ro.score if reward_mode == "graded" else float(grade["reward"])
    return ro


def summarize_rollouts(rollouts: list[Rollout]) -> dict[str, Any]:
    n = len(rollouts)
    turns = sum(len(r.turns) for r in rollouts)
    per_task: dict[str, dict[str, Any]] = {}
    failure_modes: dict[str, int] = {}
    outcomes: list[dict[str, Any]] = []
    for r in rollouts:
        fm = classify_episode_failure(r)
        failure_modes[fm] = failure_modes.get(fm, 0) + 1
        c = per_task.setdefault(
            r.task,
            {"episodes": 0, "strict_pass": 0, "parse_failures": 0, "rejected": 0, "score_sum": 0.0, "failure_modes": {}},
        )
        c["episodes"] += 1
        c["strict_pass"] += int(r.strict_pass)
        c["parse_failures"] += r.parse_failures
        c["rejected"] += int(not r.verified)
        c["score_sum"] += float(r.score)
        c["failure_modes"][fm] = c["failure_modes"].get(fm, 0) + 1
        outcomes.append({
            "task": r.task,
            "seed": r.seed,
            "strict_pass": r.strict_pass,
            "score": round(float(r.score), 4),
            "reward": round(float(r.reward), 4),
            "status": r.status,
            "failure_mode": fm,
            "parse_failures": r.parse_failures,
            "turns": len(r.turns),
            "details": (r.report or {}).get("details"),
        })
    for c in per_task.values():
        c["mean_score"] = round(c.pop("score_sum") / max(1, c["episodes"]), 4)
    return {
        "episodes": n,
        "strict_pass": sum(int(r.strict_pass) for r in rollouts),
        "strict_pass_rate": round(sum(int(r.strict_pass) for r in rollouts) / n, 4) if n else None,
        "mean_score": round(sum(float(r.score) for r in rollouts) / n, 4) if n else None,
        "verified": sum(int(r.verified) for r in rollouts),
        "rejected": sum(int(not r.verified) for r in rollouts),
        "turns": turns,
        "parse_failures": sum(r.parse_failures for r in rollouts),
        "parse_failure_rate": round(sum(r.parse_failures for r in rollouts) / turns, 4) if turns else None,
        "truncated_prompts": sum(int(t.truncated_prompt) for r in rollouts for t in r.turns),
        "mean_turns": round(turns / n, 3) if n else None,
        "generated_tokens": sum(r.generated_tokens for r in rollouts),
        "failure_modes": failure_modes,
        "per_task": per_task,
        "episode_outcomes": outcomes,
    }


def tamper_check(rollouts: list[Rollout]) -> dict[str, int]:
    """Edit sealed records (flip strict_pass, replace the last decision) and count replay rejections."""
    scorer = lb.LabDojoVerifiedReward()
    out = {"records": 0, "rejected": 0}
    for r in rollouts:
        if r.record is None:
            continue
        for edit in ("outcome", "action"):
            rec = copy.deepcopy(r.record)
            if edit == "outcome":
                report = rec.setdefault("report", {})
                report["strict_pass"] = not report.get("strict_pass", False)
            else:
                turns = rec.get("training", {}).get("turns", [])
                if not turns:
                    continue
                turns[-1]["decision"] = {"submit": {}} if turns[-1].get("decision") != {"submit": {}} else {"action": {}}
            out["records"] += 1
            out["rejected"] += scorer.score_record(rec, r.spec) is None
    return out


def evaluate(model, tokenizer, pairs: list[tuple[str, int]], *, max_turns: int, max_new_tokens: int,
             max_context: int, reward_mode: str = "strict", enable_thinking: bool = False) -> tuple[dict[str, Any], list[Rollout]]:
    scorer = lb.LabDojoVerifiedReward()
    rollouts = [rollout_episode(model, tokenizer, t, s, scorer, max_turns=max_turns, max_new_tokens=max_new_tokens,
                                max_context=max_context, sample=False, reward_mode=reward_mode,
                                enable_thinking=enable_thinking) for t, s in pairs]
    summary = summarize_rollouts(rollouts)
    summary["decode"] = "greedy"
    summary["tamper_check"] = tamper_check(rollouts)
    summary["replay_reject_reasons"] = dict(scorer.counts["reasons"])
    return summary, rollouts


# ---------------------------------------------------------------- log-probs


def completion_logprobs(model, prompt_ids: list[int], completion_ids: list[int]) -> torch.Tensor:
    device = next(model.parameters()).device
    ids = torch.tensor([prompt_ids + completion_ids], dtype=torch.long, device=device)
    logits = model(ids, attention_mask=torch.ones_like(ids)).logits[0, :-1].float()
    targets = ids[0, 1:]
    lp = torch.log_softmax(logits, dim=-1).gather(-1, targets[:, None])[:, 0]
    return lp[len(prompt_ids) - 1:]


class ReferenceWeights:
    """Snapshot of trainable weights, swapped in to get reference log-probs (the policy after SFT)."""

    def __init__(self, model) -> None:
        self.ref = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    @contextlib.contextmanager
    def use(self, model):
        """Swap the reference weights in once, and restore the current weights on exit."""
        params = dict(model.named_parameters())
        with torch.no_grad():
            current = {n: params[n].detach().clone() for n in self.ref}
            for n, v in self.ref.items():
                params[n].copy_(v)
        try:
            yield model
        finally:
            with torch.no_grad():
                for n, v in current.items():
                    params[n].copy_(v)

    @torch.no_grad()
    def logprobs(self, model, prompt_ids, completion_ids) -> torch.Tensor:
        with self.use(model):
            return completion_logprobs(model, prompt_ids, completion_ids)


# ---------------------------------------------------------------- SFT


def sft_examples(rows: list[dict], tokenizer, max_context: int, *, enable_thinking: bool = False) -> list[tuple[list[int], list[int]]]:
    out = []
    eos = tokenizer.eos_token_id
    for r in rows:
        prompt = render_chat(tokenizer, r["prompt"], True, enable_thinking=enable_thinking)
        p_ids = tokenizer.encode(prompt, add_special_tokens=False)
        c_ids = tokenizer.encode(r["answer"], add_special_tokens=False) + [eos]
        if len(p_ids) + len(c_ids) > max_context:
            p_ids = p_ids[-(max_context - len(c_ids)):]
        out.append((p_ids, c_ids))
    return out


def train_sft_stage(model, tokenizer, rows: list[dict], *, steps: int, batch_size: int, lr: float,
                    max_context: int, seed: int, prof: PhaseProfiler, enable_thinking: bool = False) -> dict[str, Any]:
    examples = sft_examples(rows, tokenizer, max_context, enable_thinking=enable_thinking)
    rng = random.Random(seed)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    pad = tokenizer.pad_token_id
    device = next(model.parameters()).device
    losses, tokens_total = [], 0
    t_start = time.perf_counter()
    model.train()
    for _ in range(steps):
        prof.start()
        batch = [examples[rng.randrange(len(examples))] for _ in range(batch_size)]
        width = max(len(p) + len(c) for p, c in batch)
        ids = torch.full((len(batch), width), pad, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        labels = torch.full((len(batch), width), -100, dtype=torch.long)
        n_tok = 0
        for i, (p, c) in enumerate(batch):
            seq = p + c
            ids[i, :len(seq)] = torch.tensor(seq)
            mask[i, :len(seq)] = 1
            labels[i, len(p):len(seq)] = torch.tensor(c)
            n_tok += len(c)
        prof.mark("data")
        ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)
        logits = model(ids, attention_mask=mask).logits[:, :-1].float()
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1), ignore_index=-100)
        prof.mark("forward")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        prof.mark("backward")
        opt.step()
        prof.mark("optimizer")
        losses.append(float(loss.detach()))
        tokens_total += n_tok
        prof.end(n_tok, loss=round(losses[-1], 5), completion_tokens=n_tok)
    model.eval()
    wall = time.perf_counter() - t_start
    return {"examples": len(examples), "steps": steps, "batch_size": batch_size, "lr": lr,
            "loss_first": round(losses[0], 4) if losses else None, "loss_last": round(losses[-1], 4) if losses else None,
            "losses": [round(x, 4) for x in losses], "completion_tokens": tokens_total,
            "wall_s": round(wall, 3), "completion_tokens_per_s": round(tokens_total / wall, 2) if wall > 0 else None}


# ---------------------------------------------------------------- GRPO


def group_advantages(rewards: list[float]) -> list[float]:
    mean = sum(rewards) / len(rewards)
    var = sum((r - mean) ** 2 for r in rewards) / len(rewards)
    std = math.sqrt(var)
    if std < 1e-8:
        return [0.0] * len(rewards)
    return [(r - mean) / (std + 1e-6) for r in rewards]


def train_grpo_stage(model, tokenizer, pairs: list[tuple[str, int]], *, steps: int, group_size: int,
                     prompts_per_step: int, lr: float, kl_beta: float, temperature: float, top_p: float,
                     max_turns: int, max_new_tokens: int, max_context: int, seed: int,
                     prof: PhaseProfiler, reward_mode: str = "strict",
                     dynamic_sampling_max_rounds: int = 0, skip_zero_variance_steps: bool = False,
                     enable_thinking: bool = False) -> dict[str, Any]:
    if reward_mode not in VALID_REWARD_MODES:
        raise ValueError(f"unknown reward_mode {reward_mode!r}; expected one of {VALID_REWARD_MODES}")
    rng = random.Random(seed)
    torch.manual_seed(seed + 1)
    ref = ReferenceWeights(model) if kl_beta > 0 else None
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    scorer = lb.LabDojoVerifiedReward()
    history = []
    totals = {"rollouts": 0, "strict_pass": 0, "verified": 0, "rejected": 0, "turns": 0, "parse_failures": 0,
              "zero_variance_groups": 0, "groups": 0, "resampled_groups": 0, "skipped_zero_variance_steps": 0,
              "active_pg_steps": 0, "updates": 0}
    t_start = time.perf_counter()
    for step in range(steps):
        prof.start()
        if prompts_per_step <= len(pairs):
            initial_chosen = rng.sample(pairs, prompts_per_step)
        else:
            initial_chosen = [pairs[rng.randrange(len(pairs))] for _ in range(prompts_per_step)]
        used_in_step = set(initial_chosen)
        group_entries: list[tuple[str, int, list[Rollout], list[float], int]] = []
        for task, ep_seed in initial_chosen:
            rolls = [rollout_episode(model, tokenizer, task, ep_seed, scorer, max_turns=max_turns,
                                     max_new_tokens=max_new_tokens, max_context=max_context, sample=True,
                                     temperature=temperature, top_p=top_p, timer=prof, reward_mode=reward_mode,
                                     enable_thinking=enable_thinking) for _ in range(group_size)]
            adv = group_advantages([r.reward for r in rolls])
            round_idx = 0
            # DAPO-style dynamic resampling for zero-variance groups (#104)
            while all(a == 0.0 for a in adv) and round_idx < max(0, int(dynamic_sampling_max_rounds)):
                round_idx += 1
                totals["resampled_groups"] += 1
                cands = [p for p in pairs if p not in used_in_step] or list(pairs)
                ntask, nseed = cands[rng.randrange(len(cands))]
                used_in_step.add((ntask, nseed))
                cand_rolls = [rollout_episode(model, tokenizer, ntask, nseed, scorer, max_turns=max_turns,
                                              max_new_tokens=max_new_tokens, max_context=max_context, sample=True,
                                              temperature=temperature, top_p=top_p, timer=prof, reward_mode=reward_mode,
                                              enable_thinking=enable_thinking) for _ in range(group_size)]
                cand_adv = group_advantages([r.reward for r in cand_rolls])
                task, ep_seed, rolls, adv = ntask, nseed, cand_rolls, cand_adv
            totals["groups"] += 1
            totals["zero_variance_groups"] += int(all(a == 0.0 for a in adv))
            group_entries.append((task, ep_seed, rolls, adv, round_idx))
        prof.mark("rollout_other")

        groups = [(rolls, adv) for _, _, rolls, adv, _ in group_entries]
        chosen = [(task, ep_seed) for task, ep_seed, _, _, _ in group_entries]
        has_pg_signal = any(a != 0.0 for _, adv in groups for a in adv)
        n_completion_tokens = sum(len(t.completion_ids) for rolls, _ in groups for r in rolls for t in r.turns)
        denom = max(1, n_completion_tokens)
        opt.zero_grad(set_to_none=True)
        pg_total, kl_total, updated = 0.0, 0.0, False
        if skip_zero_variance_steps and not has_pg_signal:
            totals["skipped_zero_variance_steps"] += 1
            prof.mark("logprob_forward_backward")
            prof.mark("optimizer")
        else:
            # Reference log-probs first: swapping weights in place would invalidate a live autograd graph.
            ref_lp: dict[tuple[int, int, int], torch.Tensor] = {}
            if ref is not None:
                with ref.use(model), torch.no_grad():
                    for gi, (rolls, _) in enumerate(groups):
                        for ri, r in enumerate(rolls):
                            for ti, t in enumerate(r.turns):
                                if t.completion_ids:
                                    ref_lp[(gi, ri, ti)] = completion_logprobs(model, t.prompt_ids, t.completion_ids)
            model.train()
            for gi, (rolls, adv) in enumerate(groups):
                for ri, (r, a) in enumerate(zip(rolls, adv)):
                    for ti, t in enumerate(r.turns):
                        if not t.completion_ids:
                            continue
                        lp = completion_logprobs(model, t.prompt_ids, t.completion_ids)
                        loss = -(a * lp.sum()) / denom
                        if ref is not None:
                            rlp = ref_lp[(gi, ri, ti)]
                            diff = rlp - lp
                            kl = torch.exp(diff) - diff - 1
                            loss = loss + kl_beta * kl.sum() / denom
                            kl_total += float(kl.sum().detach())
                        if a != 0.0 or ref is not None:
                            loss.backward()
                            updated = True
                        pg_total += float((a * lp.sum()).detach())
            prof.mark("logprob_forward_backward")
            if updated:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                totals["updates"] += 1
                if has_pg_signal:
                    totals["active_pg_steps"] += 1
            prof.mark("optimizer")
            model.eval()

        rolls_all = [r for rolls, _ in groups for r in rolls]
        s = summarize_rollouts(rolls_all)
        for k_total, k_s in (("rollouts", "episodes"), ("strict_pass", "strict_pass"), ("verified", "verified"),
                             ("rejected", "rejected"), ("turns", "turns"), ("parse_failures", "parse_failures")):
            totals[k_total] += s[k_s]
        group_logs = [
            {
                "task": task,
                "seed": ep_seed,
                "rewards": [round(float(r.reward), 4) for r in rolls],
                "scores": [round(float(r.score), 4) for r in rolls],
                "strict_passes": [int(r.strict_pass) for r in rolls],
                "zero_variance": all(a == 0.0 for a in adv),
                "resample_round": round_idx,
            }
            for task, ep_seed, rolls, adv, round_idx in group_entries
        ]
        row = {
            "step": step,
            "pairs": [f"{t}:{sd}" for t, sd in chosen],
            "groups": group_logs,
            "reward_mean": round(sum(r.reward for r in rolls_all) / len(rolls_all), 4),
            "score_mean": round(sum(r.score for r in rolls_all) / len(rolls_all), 4),
            "strict_pass": s["strict_pass"],
            "rollouts": s["episodes"],
            "rejected": s["rejected"],
            "parse_failures": s["parse_failures"],
            "turns": s["turns"],
            "zero_variance_groups": sum(int(g["zero_variance"]) for g in group_logs),
            "policy_gradient_term": round(pg_total / denom, 6),
            "kl_sum": round(kl_total / denom, 6),
            "updated": updated,
            "generated_tokens": s["generated_tokens"],
        }
        history.append(row)
        prof.end(len(rolls_all), **{k: row[k] for k in ("reward_mean", "generated_tokens", "updated")})
    wall = time.perf_counter() - t_start
    return {
        "steps": steps, "group_size": group_size, "prompts_per_step": prompts_per_step, "lr": lr,
        "kl_beta": kl_beta, "temperature": temperature, "top_p": top_p, "reward_mode": reward_mode,
        "dynamic_sampling_max_rounds": dynamic_sampling_max_rounds,
        "skip_zero_variance_steps": skip_zero_variance_steps,
        "enable_thinking": enable_thinking,
        "history": history, "totals": totals,
        "replay_reject_reasons": dict(scorer.counts["reasons"]), "wall_s": round(wall, 3),
        "rollouts_per_s": round(totals["rollouts"] / wall, 4) if wall > 0 else None,
    }


# ---------------------------------------------------------------- splits


def pick_disjoint_dev_seeds(exclude: set[int], n: int, start: int = 0) -> list[int]:
    """Return the first `n` LabDojo dev-split seeds >= `start` not in `exclude` (#104)."""
    theta = lb._load().theta
    out: list[int] = []
    seed = start
    while len(out) < n:
        if seed not in exclude and theta.split_of(seed) == "dev":
            out.append(seed)
        seed += 1
        if seed > 100_000:
            raise ValueError(f"could not find {n} disjoint dev seeds starting at {start}")
    return out


def parse_task_demo_seeds(specs: list[str] | None) -> dict[str, list[int]]:
    """Parse CLI specs like ['colorimeter=0:16', 'queue=0,1,2,3,4,5,6,7'] into per-task seed lists (#105)."""
    out: dict[str, list[int]] = {}
    for spec in specs or []:
        if "=" not in spec:
            raise ValueError(f"invalid --task-demo-seeds entry {spec!r}; expected task=s1,s2 or task=start:stop")
        task, raw = spec.split("=", 1)
        task = task.strip()
        if ":" in raw and "," not in raw:
            a, b = (int(x.strip()) for x in raw.split(":", 1))
            seeds = list(range(a, b))
        else:
            seeds = [int(x.strip()) for x in raw.split(",") if x.strip()]
        if not task or not seeds:
            raise ValueError(f"empty task or seed list in {spec!r}")
        out[task] = seeds
    return out


def split_seeds(
    train_seeds: list[int],
    eval_seeds: list[int],
    *,
    demo_seeds: list[int] | None = None,
    task_demo_seeds: dict[str, list[int]] | None = None,
    tasks: list[str] | None = None,
    allow_demo_grpo_overlap: bool = False,
) -> dict[str, Any]:
    """Validate dev/public seed splits and enforce disjoint SFT demo vs GRPO training seeds (#104)."""
    theta = lb._load().theta
    train_splits = {s: theta.split_of(s) for s in train_seeds}
    eval_splits = {s: theta.split_of(s) for s in eval_seeds}
    bad_train = [s for s, v in train_splits.items() if v != "dev"]
    bad_eval = [s for s, v in eval_splits.items() if v != "public"]
    if bad_train:
        raise ValueError(f"training episode seeds must be in LabDojo's dev split; not dev: {bad_train}")
    if bad_eval:
        raise ValueError(f"held-out episode seeds must be in LabDojo's public split; not public: {bad_eval}")
    all_demo: set[int] = set(demo_seeds or [])
    for s_list in (task_demo_seeds or {}).values():
        all_demo.update(s_list)
    bad_demo = sorted(s for s in all_demo if theta.split_of(s) != "dev")
    if bad_demo:
        raise ValueError(f"demonstration seeds must be in LabDojo's dev split; not dev: {bad_demo}")

    overlap: list[tuple[str, int]] = []
    if demo_seeds is not None or task_demo_seeds:
        task_list = list(tasks) if tasks is not None else sorted(set(task_demo_seeds or {"*"}))
        train_set = set(train_seeds)
        for t in task_list:
            t_demos = set((task_demo_seeds or {}).get(t, demo_seeds or []))
            for s in sorted(t_demos & train_set):
                overlap.append((t, s))
        if overlap and not allow_demo_grpo_overlap:
            raise ValueError(
                f"GRPO training episode seeds overlap SFT demonstration seeds: {overlap[:8]}; "
                "use disjoint dev seeds for GRPO (#104) or pass --allow-demo-grpo-overlap."
            )
    return {
        "train_split": "dev",
        "train_seeds": list(train_seeds),
        "demo_seeds": list(demo_seeds) if demo_seeds is not None else None,
        "task_demo_seeds": {k: list(v) for k, v in (task_demo_seeds or {}).items()},
        "demo_grpo_overlap_count": len(overlap),
        "eval_split": "public",
        "eval_seeds": list(eval_seeds),
    }


def inspect_task_seed_coverage(per_task_seeds: dict[str, list[int]]) -> dict[str, Any]:
    """Audit SFT demonstration diversity on queue (2x2 calibration x order) and colorimeter concentration bins (#105)."""
    report: dict[str, Any] = {}
    if "queue" in per_task_seeds:
        quadrants: dict[str, int] = {}
        for s in per_task_seeds["queue"]:
            ep = lb.reference_episode("queue", s)
            sub = ep["decisions"][-1]["submit"]
            key = f"cal={sub['calibrated_s2']}|order={','.join(sub['order'])}"
            quadrants[key] = quadrants.get(key, 0) + 1
        report["queue"] = {
            "n_seeds": len(per_task_seeds["queue"]),
            "quadrants": quadrants,
            "quadrants_covered": len(quadrants),
            "all_4_quadrants_covered": len(quadrants) == 4,
        }
    if "colorimeter" in per_task_seeds:
        vals = [
            float(lb.reference_episode("colorimeter", s)["decisions"][-1]["submit"]["concentration_mM"])
            for s in per_task_seeds["colorimeter"]
        ]
        bins = {
            "low_lt_0.055": sum(1 for v in vals if v < 0.055),
            "mid_0.055_0.095": sum(1 for v in vals if 0.055 <= v <= 0.095),
            "high_gt_0.095": sum(1 for v in vals if v > 0.095),
        }
        report["colorimeter"] = {
            "n_seeds": len(vals),
            "min_mM": round(min(vals), 5) if vals else None,
            "max_mM": round(max(vals), 5) if vals else None,
            "bins": bins,
            "covers_all_3_bins": all(c > 0 for c in bins.values()),
        }
    return report


def host_info() -> dict[str, Any]:
    info = {"python": platform.python_version(), "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
            "threads": torch.get_num_threads()}
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
    return info
