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


def render_chat(tokenizer, messages: list[dict], add_generation_prompt: bool = True) -> str:
    """Tokenizer chat template when the model has one, else the bridge's plain layout."""
    if getattr(tokenizer, "chat_template", None):
        kwargs: dict[str, Any] = {}
        template = tokenizer.chat_template if isinstance(tokenizer.chat_template, str) else ""
        if "enable_thinking" in template:
            kwargs["enable_thinking"] = False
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


@dataclass
class Rollout:
    task: str
    seed: int
    turns: list[Turn] = field(default_factory=list)
    record: dict | None = None
    spec: Any = None
    reward: float = 0.0
    verified: bool = False
    strict_pass: bool = False
    parse_failures: int = 0
    reject_reason: str | None = None
    status: str | None = None
    generated_tokens: int = 0
    prompt_tokens: int = 0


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
                    temperature: float = 1.0, top_p: float = 1.0, timer: PhaseProfiler | None = None) -> Rollout:
    """Play one full episode with the current policy, seal it, and score it only through replay."""
    ep = lb.LabDojoTextEpisode(task, seed, max_turns=max_turns)
    ro = Rollout(task, seed, spec=ep.spec)
    stop = set(_stop_ids(model, tokenizer))
    try:
        while not ep.done:
            text = render_chat(tokenizer, ep.messages, True)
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
        ro.record = ep.finish()
    finally:
        ep.close()
    ro.parse_failures = ep.parse_failures
    before = scorer.counts["rejected"]
    grade = scorer.score_record(ro.record, ep.spec)
    if timer:
        timer.mark("reward_replay_verify")
    if grade is None:
        ro.verified = False
        reasons = scorer.counts["reasons"]
        ro.reject_reason = "rejected" if scorer.counts["rejected"] > before else "unknown"
        del reasons
        ro.reward = 0.0
    else:
        ro.verified = True
        ro.strict_pass = bool(grade["strict_pass"])
        ro.status = grade.get("status")
        ro.reward = float(grade["reward"])
    return ro


def summarize_rollouts(rollouts: list[Rollout]) -> dict[str, Any]:
    n = len(rollouts)
    turns = sum(len(r.turns) for r in rollouts)
    per_task: dict[str, dict[str, int]] = {}
    for r in rollouts:
        c = per_task.setdefault(r.task, {"episodes": 0, "strict_pass": 0, "parse_failures": 0, "rejected": 0})
        c["episodes"] += 1
        c["strict_pass"] += int(r.strict_pass)
        c["parse_failures"] += r.parse_failures
        c["rejected"] += int(not r.verified)
    return {
        "episodes": n,
        "strict_pass": sum(int(r.strict_pass) for r in rollouts),
        "strict_pass_rate": round(sum(int(r.strict_pass) for r in rollouts) / n, 4) if n else None,
        "verified": sum(int(r.verified) for r in rollouts),
        "rejected": sum(int(not r.verified) for r in rollouts),
        "turns": turns,
        "parse_failures": sum(r.parse_failures for r in rollouts),
        "parse_failure_rate": round(sum(r.parse_failures for r in rollouts) / turns, 4) if turns else None,
        "truncated_prompts": sum(int(t.truncated_prompt) for r in rollouts for t in r.turns),
        "mean_turns": round(turns / n, 3) if n else None,
        "generated_tokens": sum(r.generated_tokens for r in rollouts),
        "per_task": per_task,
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
             max_context: int) -> tuple[dict[str, Any], list[Rollout]]:
    scorer = lb.LabDojoVerifiedReward()
    rollouts = [rollout_episode(model, tokenizer, t, s, scorer, max_turns=max_turns, max_new_tokens=max_new_tokens,
                                max_context=max_context, sample=False) for t, s in pairs]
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


def sft_examples(rows: list[dict], tokenizer, max_context: int) -> list[tuple[list[int], list[int]]]:
    out = []
    eos = tokenizer.eos_token_id
    for r in rows:
        prompt = render_chat(tokenizer, r["prompt"], True)
        p_ids = tokenizer.encode(prompt, add_special_tokens=False)
        c_ids = tokenizer.encode(r["answer"], add_special_tokens=False) + [eos]
        if len(p_ids) + len(c_ids) > max_context:
            p_ids = p_ids[-(max_context - len(c_ids)):]
        out.append((p_ids, c_ids))
    return out


def train_sft_stage(model, tokenizer, rows: list[dict], *, steps: int, batch_size: int, lr: float,
                    max_context: int, seed: int, prof: PhaseProfiler) -> dict[str, Any]:
    examples = sft_examples(rows, tokenizer, max_context)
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
                     prof: PhaseProfiler) -> dict[str, Any]:
    rng = random.Random(seed)
    torch.manual_seed(seed + 1)
    ref = ReferenceWeights(model) if kl_beta > 0 else None
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    scorer = lb.LabDojoVerifiedReward()
    history = []
    totals = {"rollouts": 0, "strict_pass": 0, "verified": 0, "rejected": 0, "turns": 0, "parse_failures": 0,
              "zero_variance_groups": 0, "groups": 0, "updates": 0}
    t_start = time.perf_counter()
    for step in range(steps):
        prof.start()
        if prompts_per_step <= len(pairs):
            chosen = rng.sample(pairs, prompts_per_step)
        else:
            chosen = [pairs[rng.randrange(len(pairs))] for _ in range(prompts_per_step)]
        groups: list[tuple[list[Rollout], list[float]]] = []
        for task, ep_seed in chosen:
            rolls = [rollout_episode(model, tokenizer, task, ep_seed, scorer, max_turns=max_turns,
                                     max_new_tokens=max_new_tokens, max_context=max_context, sample=True,
                                     temperature=temperature, top_p=top_p, timer=prof) for _ in range(group_size)]
            adv = group_advantages([r.reward for r in rolls])
            totals["groups"] += 1
            totals["zero_variance_groups"] += int(all(a == 0.0 for a in adv))
            groups.append((rolls, adv))
        prof.mark("rollout_other")

        n_completion_tokens = sum(len(t.completion_ids) for rolls, _ in groups for r in rolls for t in r.turns)
        denom = max(1, n_completion_tokens)
        opt.zero_grad(set_to_none=True)
        pg_total, kl_total, updated = 0.0, 0.0, False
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
        prof.mark("optimizer")
        model.eval()

        rolls_all = [r for rolls, _ in groups for r in rolls]
        s = summarize_rollouts(rolls_all)
        for k_total, k_s in (("rollouts", "episodes"), ("strict_pass", "strict_pass"), ("verified", "verified"),
                             ("rejected", "rejected"), ("turns", "turns"), ("parse_failures", "parse_failures")):
            totals[k_total] += s[k_s]
        row = {"step": step, "pairs": [f"{t}:{sd}" for t, sd in chosen], "reward_mean": round(
            sum(r.reward for r in rolls_all) / len(rolls_all), 4), "strict_pass": s["strict_pass"],
            "rollouts": s["episodes"], "rejected": s["rejected"], "parse_failures": s["parse_failures"],
            "turns": s["turns"], "zero_variance_groups": sum(int(all(a == 0 for a in adv)) for _, adv in groups),
            "policy_gradient_term": round(pg_total / denom, 6), "kl_sum": round(kl_total / denom, 6),
            "updated": updated, "generated_tokens": s["generated_tokens"]}
        history.append(row)
        prof.end(len(rolls_all), **{k: row[k] for k in ("reward_mean", "generated_tokens", "updated")})
    wall = time.perf_counter() - t_start
    return {"steps": steps, "group_size": group_size, "prompts_per_step": prompts_per_step, "lr": lr,
            "kl_beta": kl_beta, "temperature": temperature, "top_p": top_p, "history": history, "totals": totals,
            "replay_reject_reasons": dict(scorer.counts["reasons"]), "wall_s": round(wall, 3),
            "rollouts_per_s": round(totals["rollouts"] / wall, 4) if wall > 0 else None}


# ---------------------------------------------------------------- splits


def split_seeds(train_seeds: list[int], eval_seeds: list[int]) -> dict[str, Any]:
    theta = lb._load().theta
    train_splits = {s: theta.split_of(s) for s in train_seeds}
    eval_splits = {s: theta.split_of(s) for s in eval_seeds}
    bad_train = [s for s, v in train_splits.items() if v != "dev"]
    bad_eval = [s for s, v in eval_splits.items() if v != "public"]
    if bad_train:
        raise ValueError(f"training episode seeds must be in LabDojo's dev split; not dev: {bad_train}")
    if bad_eval:
        raise ValueError(f"held-out episode seeds must be in LabDojo's public split; not public: {bad_eval}")
    return {"train_split": "dev", "train_seeds": train_seeds, "eval_split": "public", "eval_seeds": eval_seeds}


def host_info() -> dict[str, Any]:
    info = {"python": platform.python_version(), "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
            "threads": torch.get_num_threads()}
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
    return info
