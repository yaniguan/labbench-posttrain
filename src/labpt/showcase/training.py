"""Glue between the showcase data/verifiers and the repo trainers (posttrain.sft, posttrain.grpo).

- :func:`load_chat_examples` turns dataset rows into ``{"prompt", "completion"}``
  pairs by applying the tokenizer chat template to ``messages`` (completion-only
  loss is the trainer's ``completion_mask``).
- :func:`make_reward_fn` adapts the true verifier or the format-only control to
  the ``reward_fn(prompt, completion, meta) -> Reward`` contract of ``train_grpo``.
- :class:`SFTTelemetry` and :class:`GRPOTelemetry` are ``StepLogger`` subclasses
  that turn each trainer step into one :class:`ShowcaseStepLogger` row with the
  fixed showcase fields (timings, tokens/s, peak memory, reward components,
  zero-variance fraction, truncation). GRPO timing and NVTX ranges come from
  thin wrappers around the trainer's rollout, scoring, collate (start of the
  forward/backward phase), and grad-norm (start of the optimizer phase) calls;
  the trainer code itself is unchanged.
"""

from __future__ import annotations

import contextlib
import inspect
import random
import resource
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from posttrain.metrics import StepLogger, StepRecord

from .datasets import load_split
from .env import ShowcaseEnv
from .evaluation import render_chat
from .telemetry import ShowcaseStepLogger, ZeroVarianceMonitor, cuda_peak_mem_gb


def peft_available() -> bool:
    try:
        import peft  # noqa: F401
    except ImportError:
        return False
    return True


def peak_mem_gb() -> dict[str, float | None]:
    """CUDA peak allocation if available, plus the process peak RSS."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_gb = rss / 1e9 if sys.platform == "darwin" else rss / 1e6
    return {"gpu_mem_peak_gb": cuda_peak_mem_gb(), "cpu_rss_peak_gb": round(rss_gb, 3)}


# --------------------------------------------------------------------------- data


def load_chat_examples(
    data_dir: str | Path,
    skills: Sequence[str],
    split: str,
    tokenizer: Any,
    n_per_skill: int | None = None,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Multi-task chat examples: prompt = chat template applied to ``messages``, completion = reference."""
    out: list[dict[str, Any]] = []
    for skill in skills:
        for row in load_split(data_dir, skill, split, n_per_skill):
            out.append({
                "prompt": render_chat(tokenizer, row["messages"]),
                "completion": row["reference"],
                "skill": skill,
                "id": row["id"],
            })
    random.Random(f"showcase-mix:{seed}").shuffle(out)
    return out


def load_grpo_prompts(
    data_dir: str | Path,
    skills: Sequence[str],
    tokenizer: Any,
    split: str = "train_grpo",
    n_per_skill: int | None = None,
    keep_ids: set[str] | None = None,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """GRPO prompt dicts ``{"prompt", "row", "skill", "id"}``; ``row`` is passed to the verifier as meta."""
    out = []
    for skill in skills:
        for row in load_split(data_dir, skill, split, None if keep_ids else n_per_skill):
            if keep_ids is not None and row["id"] not in keep_ids:
                continue
            out.append({"prompt": render_chat(tokenizer, row["messages"]), "row": row, "skill": skill, "id": row["id"]})
            if keep_ids is not None and n_per_skill and sum(1 for o in out if o["skill"] == skill) >= n_per_skill:
                break
    random.Random(f"showcase-grpo:{seed}").shuffle(out)
    return out


# --------------------------------------------------------------------------- reward


@dataclass
class ShowcaseReward:
    """Reward object for ``train_grpo`` (same fields as ``bioenvs.base.Reward``, without its import chain)."""

    value: float
    parsed: bool
    components: dict[str, float] = field(default_factory=dict)

    def gdpo_channels(self) -> dict[str, float]:
        return {k: float(v) for k, v in self.components.items() if k.startswith("reward/")}


class RewardRecorder:
    """Collects the verifier breakdowns of one step (strict flags and components)."""

    def __init__(self) -> None:
        self.breakdowns: list[dict[str, Any]] = []
        self.score_s = 0.0

    def reset(self) -> None:
        self.breakdowns = []
        self.score_s = 0.0


def make_reward_fn(reward: str = "true", recorder: RewardRecorder | None = None):
    """``reward_fn(prompt, completion, meta)`` for ``train_grpo``: true verifier or the format-only control."""
    from .telemetry import nvtx_range

    envs: dict[str, ShowcaseEnv] = {}

    def reward_fn(prompt: str, completion: str, meta: Mapping[str, Any]) -> ShowcaseReward:
        row = meta["row"]
        skill = row["skill"]
        env = envs.setdefault(skill, ShowcaseEnv(skill, reward))
        t0 = time.perf_counter()
        with nvtx_range("score"):
            try:
                res = env.score(row, completion)
            except Exception as exc:  # noqa: BLE001 - a crashing verifier scores zero
                res = {"total": 0.0, "strict_pass": False, "parsed": False, "components": {}, "error": repr(exc)}
        if recorder is not None:
            recorder.score_s += time.perf_counter() - t0
            recorder.breakdowns.append({"total": res["total"], "strict_pass": res["strict_pass"], "parsed": res["parsed"],
                                        "components": res.get("components", {}), "skill": skill})
        comps = {f"reward/{k}": float(v) for k, v in (res.get("components") or {}).items()}
        return ShowcaseReward(value=float(res["total"]), parsed=bool(res["parsed"]), components=comps)

    return reward_fn


# --------------------------------------------------------------------------- SFT telemetry


def sft_batch_indices(n_examples: int, step: int, batch_size: int, seed: int) -> list[int]:
    """Example indices of SFT step ``step``; mirrors the epoch shuffle of ``posttrain.sft.train_sft``."""
    out = []
    for i in range(batch_size):
        epoch, rem = divmod(step * batch_size + i, n_examples)
        order = list(range(n_examples))
        random.Random(f"sft:{seed}:{epoch}").shuffle(order)
        out.append(order[rem])
    return out


class SFTTelemetry(StepLogger):
    """Per-step SFT row: loss, lr, grad norm, tokens/s, step time, peak memory; steps the torch profiler."""

    def __init__(self, path: str | Path, examples: Sequence[Mapping[str, Any]], tokenizer: Any, *, batch_size: int, seed: int,
                 max_length: int, lr: float, steps: int | None = None, warmup_ratio: float = 0.0,
                 lr_schedule: str = "constant", min_lr_ratio: float = 0.1,
                 profiler: Any | None = None, run_meta: Mapping[str, Any] | None = None) -> None:
        super().__init__(None)
        self.out = ShowcaseStepLogger(path, run_meta)
        self.lengths = []
        for ex in examples:
            n = len(tokenizer.encode(ex["prompt"], add_special_tokens=False)) + len(tokenizer.encode(ex["completion"], add_special_tokens=False)) + 1
            self.lengths.append(min(n, max_length))
        self.bs = max(1, min(batch_size, len(examples)))
        self.seed = seed
        self.lr = lr
        self.steps = steps
        self.warmup_ratio = warmup_ratio
        self.lr_schedule = lr_schedule
        self.min_lr_ratio = min_lr_ratio
        self.profiler = profiler
        self.t_last = time.perf_counter()

    def _step_lr(self, step: int) -> float:
        if self.steps is None or (self.lr_schedule == "constant" and self.warmup_ratio <= 0.0):
            return self.lr
        from posttrain.sft import _scheduled_lr

        return _scheduled_lr(step, self.steps, self.lr, self.lr_schedule, self.warmup_ratio, self.min_lr_ratio)

    def add(self, row: StepRecord) -> None:
        super().add(row)
        now = time.perf_counter()
        dt = now - self.t_last
        self.t_last = now
        n_tok = sum(self.lengths[i] for i in sft_batch_indices(len(self.lengths), row.step, self.bs, self.seed))
        mem = peak_mem_gb()
        self.out.log(row.step, "sft", loss=row.loss, grad_norm=row.grad_norm, train_s=round(dt, 4),
                     tokens_per_s=round(n_tok / dt, 1) if dt > 0 else None, gpu_mem_peak_gb=mem["gpu_mem_peak_gb"],
                     lr=self._step_lr(row.step), step_time_s=round(dt, 4), tokens=n_tok, cpu_rss_peak_gb=mem["cpu_rss_peak_gb"],
                     grad_norm_by_group=row.grad_norm_by_group)
        if self.profiler is not None:
            self.profiler.step()


# --------------------------------------------------------------------------- GRPO telemetry


class ZeroVarianceAbort(RuntimeError):
    """Raised from the step logger when the zero-variance abort rule fires."""


class GRPOTelemetry(StepLogger):
    """Per-step GRPO row with rollout/score/fwd-bwd/optimizer timings, reward stats, and the abort rule."""

    def __init__(self, path: str | Path, recorder: RewardRecorder, *, group_size: int, max_new_tokens: int,
                 monitor: ZeroVarianceMonitor | None = None, profiler: Any | None = None,
                 run_meta: Mapping[str, Any] | None = None) -> None:
        super().__init__(None)
        self.out = ShowcaseStepLogger(path, run_meta)
        self.recorder = recorder
        self.group_size = group_size
        self.max_new = max_new_tokens
        self.monitor = monitor or ZeroVarianceMonitor()
        self.profiler = profiler
        self._reset_step()

    def _reset_step(self) -> None:
        self.t_step = time.perf_counter()
        self.rollout_s = 0.0
        self.fwd_bwd_s = 0.0
        self.opt_s = 0.0
        self.gen_tokens = 0
        self.resp_lens: list[int] = []
        self.truncated: list[bool] = []
        self.prompt_cut: list[bool] = []
        self.phase: str | None = None
        self.t_phase = 0.0
        self.recorder.reset()

    # ---- wrappers installed around posttrain.grpo internals
    def _close_phase(self) -> None:
        from .telemetry import _torch

        now = time.perf_counter()
        if self.phase == "fwd_bwd":
            self.fwd_bwd_s += now - self.t_phase
        elif self.phase == "opt":
            self.opt_s += now - self.t_phase
        if self.phase is not None:
            torch = _torch()
            if torch is not None and torch.cuda.is_available():
                torch.cuda.nvtx.range_pop()
        self.phase = None

    def _open_phase(self, name: str) -> None:
        from .telemetry import _torch

        self._close_phase()
        torch = _torch()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_push(name)
        self.phase = name
        self.t_phase = time.perf_counter()

    @contextlib.contextmanager
    def patch_trainer(self) -> Iterator[None]:
        import posttrain.grpo as g

        from .telemetry import nvtx_range

        orig = {k: getattr(g, k) for k in ("generate_rollouts", "collate_rollouts", "grad_norm")}
        orig_sig = inspect.signature(orig["generate_rollouts"])
        use_orig_sig = {"model", "tokenizer", "prompts", "max_new"} <= set(orig_sig.parameters)

        def generate_rollouts(*a: Any, **kw: Any):
            import posttrain.rl_common as rl

            from posttrain.batching import model_max_length

            self._close_phase()
            sig = orig_sig if use_orig_sig else inspect.signature(rl.generate_rollouts)
            bound = sig.bind(*a, **kw)
            bound.apply_defaults()
            model = bound.arguments["model"]
            tok = bound.arguments["tokenizer"]
            texts = bound.arguments["prompts"]
            max_new = bound.arguments["max_new"]
            limit = min(model_max_length(model, tok), rl.ROLLOUT_MAX_CONTEXT) - int(max_new)
            self.prompt_cut += [len(tok.encode(t, add_special_tokens=False)) > limit for t in texts]
            t0 = time.perf_counter()
            with nvtx_range("rollout"):
                rows = orig["generate_rollouts"](*a, **kw)
            self.rollout_s += time.perf_counter() - t0
            for r in rows:
                n = int(sum(r.completion_mask))
                self.gen_tokens += n
                self.resp_lens.append(n)
                self.truncated.append(bool(r.truncated))
            return rows

        def collate_rollouts(*a: Any, **kw: Any):
            if self.phase != "fwd_bwd":
                self._open_phase("fwd_bwd")
            return orig["collate_rollouts"](*a, **kw)

        def grad_norm(*a: Any, **kw: Any):
            out = orig["grad_norm"](*a, **kw)
            self._open_phase("opt")
            return out

        for k, fn in (("generate_rollouts", generate_rollouts), ("collate_rollouts", collate_rollouts), ("grad_norm", grad_norm)):
            setattr(g, k, fn)
        try:
            yield
        finally:
            self._close_phase()
            for k, fn in orig.items():
                setattr(g, k, fn)

    def add(self, row: StepRecord) -> None:
        from .telemetry import summarize_rewards

        super().add(row)
        self._close_phase()
        total = time.perf_counter() - self.t_step
        stats = summarize_rewards(self.recorder.breakdowns)
        zero_frac = row.zero_variance_group_fraction
        mem = peak_mem_gb()
        train_s = max(0.0, total - self.rollout_s - self.recorder.score_s)
        rec = asdict(row)
        self.out.log(
            row.step, "grpo",
            loss=row.loss,
            reward_mean=stats["reward_mean"], reward_std=stats["reward_std"], strict_rate=stats["strict_rate"],
            reward_components=stats["reward_components"],
            kl_to_sft=row.kl_to_sft, grad_norm=row.grad_norm, entropy=row.entropy,
            clip_fraction=rec.get("clip_fraction_by_prob_bucket"),
            zero_variance_fraction=zero_frac,
            response_len_mean=float(np.mean(self.resp_lens)) if self.resp_lens else None,
            truncation_rate=float(np.mean(self.truncated)) if self.truncated else None,
            prompt_truncated_frac=float(np.mean(self.prompt_cut)) if self.prompt_cut else None,
            rollout_s=round(self.rollout_s, 4), score_s=round(self.recorder.score_s, 4), train_s=round(train_s, 4),
            tokens_per_s=round(self.gen_tokens / self.rollout_s, 1) if self.rollout_s > 0 else None,
            gpu_mem_peak_gb=mem["gpu_mem_peak_gb"],
            fwd_bwd_s=round(self.fwd_bwd_s, 4), opt_s=round(self.opt_s, 4), step_time_s=round(total, 4),
            cpu_rss_peak_gb=mem["cpu_rss_peak_gb"], parse_rate=float(np.mean([b["parsed"] for b in self.recorder.breakdowns])) if self.recorder.breakdowns else None,
            n_scored=len(self.recorder.breakdowns), trainer_status=row.status, trainer_reward_mean=row.reward_mean,
            resample_rounds=(row.loss_parts or {}).get("resample_rounds"), dropped_groups=(row.loss_parts or {}).get("dropped_groups"),
            hacking_flags=row.hacking_flags,
        )
        if self.profiler is not None:
            self.profiler.step()
        aborted = self.monitor.update(zero_frac if zero_frac is not None else 0.0)
        self._reset_step()
        if aborted:
            raise ZeroVarianceAbort(
                f"zero-variance fraction above {self.monitor.threshold} for {self.monitor.patience} consecutive steps"
            )


def save_hf(model: Any, tokenizer: Any, out_dir: str | Path, adapter_dir: str | Path | None = None) -> Path:
    """Save an HF-format checkpoint (merging LoRA adapters when present) plus the tokenizer.

    With a peft model and ``adapter_dir``, the adapter alone (a few tens of MB) is
    saved there first; it is the artifact to keep, the merged copy serves evals.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    m = model
    if adapter_dir is not None and hasattr(m, "peft_config"):
        Path(adapter_dir).mkdir(parents=True, exist_ok=True)
        m.save_pretrained(adapter_dir, safe_serialization=True)
        tokenizer.save_pretrained(adapter_dir)
    if hasattr(m, "merge_and_unload"):
        m = m.merge_and_unload()
    m.save_pretrained(out, safe_serialization=True)
    tokenizer.save_pretrained(out)
    return out


__all__ = [
    "GRPOTelemetry",
    "RewardRecorder",
    "SFTTelemetry",
    "ShowcaseReward",
    "ZeroVarianceAbort",
    "load_chat_examples",
    "load_grpo_prompts",
    "make_reward_fn",
    "peak_mem_gb",
    "peft_available",
    "save_hf",
    "sft_batch_indices",
]
