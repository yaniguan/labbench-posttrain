"""Shared evaluation code: scoring, summary metrics, bootstrap statistics, chat rendering, HF generation.

Every arm (oracle, teacher, heuristic, base LLM, SFT, GRPO) is scored by the
same verifier and summarized by :func:`summarize`, so tables are comparable:
mean reward, strict pass, parse rate, strict given parse, truncation rate,
latency per item, and a bootstrap 95% CI resampled by prompt.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .common.budget import approx_token_count, compute_token_budget
from .env import verify_item


# --------------------------------------------------------------------------- scoring


def score_output(row: Mapping[str, Any], output: Any) -> dict[str, Any]:
    """Verifier breakdown for ``output`` (text or dict); verifier exceptions count as a zero, unparsed score."""
    try:
        return verify_item(row, output)
    except Exception as exc:  # noqa: BLE001 - a crashing verifier must not kill an eval run
        return {"total": 0.0, "strict_pass": False, "parsed": False, "components": {}, "error": f"verifier exception: {exc!r}"}


def eval_record(
    row: Mapping[str, Any],
    arm: str,
    output: Any,
    *,
    latency_s: float | None = None,
    truncated: bool = False,
    n_tokens: int | None = None,
    sample: int = 0,
) -> dict[str, Any]:
    res = score_output(row, output)
    text = output if isinstance(output, str) else json.dumps(output, separators=(",", ":"))
    return {
        "id": row["id"],
        "skill": row["skill"],
        "split": row["split"],
        "arm": arm,
        "sample": int(sample),
        "total": float(res["total"]),
        "strict_pass": bool(res["strict_pass"]),
        "parsed": bool(res["parsed"]),
        "components": res.get("components", {}),
        "error": res.get("error"),
        "truncated": bool(truncated),
        "n_tokens": n_tokens,
        "latency_s": latency_s,
        "output": text,
    }


# --------------------------------------------------------------------------- statistics


def bootstrap_ci(values: Sequence[float], n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return (math.nan, math.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


def per_item_means(records: Sequence[Mapping[str, Any]], key: str) -> dict[str, float]:
    """Average ``key`` over the samples of each item id (resampling unit = prompt)."""
    acc: dict[str, list[float]] = {}
    for r in records:
        acc.setdefault(r["id"], []).append(float(r[key]))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def summarize(records: Sequence[Mapping[str, Any]], n_boot: int = 2000, seed: int = 0) -> dict[str, Any]:
    """Summary metrics with bootstrap CIs over items (samples of one item are averaged first)."""
    if not records:
        return {"n_items": 0, "n_samples": 0}
    tot = per_item_means(records, "total")
    strict = per_item_means(records, "strict_pass")
    ids = sorted(tot)
    t_arr = [tot[i] for i in ids]
    s_arr = [strict[i] for i in ids]
    parsed = [bool(r["parsed"]) for r in records]
    n_parsed = sum(parsed)
    strict_given_parse = (
        float(np.mean([bool(r["strict_pass"]) for r in records if r["parsed"]])) if n_parsed else None
    )
    lat = [float(r["latency_s"]) for r in records if r.get("latency_s") is not None]
    comps: dict[str, list[float]] = {}
    for r in records:
        for k, v in (r.get("components") or {}).items():
            comps.setdefault(k, []).append(float(v))
    return {
        "n_items": len(ids),
        "n_samples": len(records),
        "mean_reward": float(np.mean(t_arr)),
        "mean_reward_ci95": bootstrap_ci(t_arr, n_boot, seed),
        "strict": float(np.mean(s_arr)),
        "strict_ci95": bootstrap_ci(s_arr, n_boot, seed + 1),
        "parse_rate": n_parsed / len(records),
        "strict_given_parse": strict_given_parse,
        "truncation_rate": float(np.mean([bool(r.get("truncated")) for r in records])),
        "latency_s_mean": float(np.mean(lat)) if lat else None,
        "latency_s_p50": float(np.percentile(lat, 50)) if lat else None,
        "latency_s_p95": float(np.percentile(lat, 95)) if lat else None,
        "components": {k: float(np.mean(v)) for k, v in sorted(comps.items())},
    }


# Skills whose eval summaries also report the subset of items with a latent fingerprint unseen in train.
LATENT_SUBSET_SKILLS = ("protocol",)


def summarize_with_subsets(records: Sequence[Mapping[str, Any]], skill: str, split: str, data_dir: str | Path = "data/showcase") -> dict[str, Any]:
    """``summarize`` plus, for ``LATENT_SUBSET_SKILLS``, ``latent_novel``: the same metrics on items whose
    coarse latent fingerprint matches no train_sft/train_grpo item."""
    out = summarize(records)
    if skill in LATENT_SUBSET_SKILLS:
        from .datasets import latent_novel_ids

        novel = latent_novel_ids(data_dir, skill, split)
        if novel is not None:
            sub = [r for r in records if r.get("id") in novel]
            out["latent_novel"] = summarize(sub)
            out["latent_novel"]["frac_of_items"] = out["latent_novel"]["n_items"] / max(1, out["n_items"])
    return out


def paired_bootstrap(
    a: Sequence[Mapping[str, Any]], b: Sequence[Mapping[str, Any]], key: str = "total", n_boot: int = 5000, seed: int = 0
) -> dict[str, Any]:
    """Paired bootstrap of mean(a) - mean(b) over the items both arms scored.

    ``p_two_sided`` is twice the smaller tail mass of the bootstrap
    differences around zero (a percentile-bootstrap test).
    """
    ma, mb = per_item_means(a, key), per_item_means(b, key)
    ids = sorted(set(ma) & set(mb))
    if not ids:
        return {"n_items": 0}
    d = np.array([ma[i] - mb[i] for i in ids])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    boots = d[idx].mean(axis=1)
    p = 2.0 * min(float(np.mean(boots <= 0.0)), float(np.mean(boots >= 0.0)))
    return {
        "n_items": len(ids),
        "key": key,
        "diff": float(d.mean()),
        "ci95": (float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))),
        "p_two_sided": min(1.0, p),
    }


def mcnemar(a: Sequence[Mapping[str, Any]], b: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Exact McNemar test on per-item strict pass (first sample of each item)."""
    from scipy.stats import binomtest

    fa = {r["id"]: bool(r["strict_pass"]) for r in a if r.get("sample", 0) == 0}
    fb = {r["id"]: bool(r["strict_pass"]) for r in b if r.get("sample", 0) == 0}
    ids = set(fa) & set(fb)
    n01 = sum(1 for i in ids if not fa[i] and fb[i])
    n10 = sum(1 for i in ids if fa[i] and not fb[i])
    n = n01 + n10
    p = float(binomtest(n10, n, 0.5).pvalue) if n else 1.0
    return {"n_items": len(ids), "a_only": n10, "b_only": n01, "p_exact": p}


# --------------------------------------------------------------------------- token budgets


def token_budget(references: Sequence[str], tokenizer: Any | None = None, max_tokens: int = 4096) -> dict[str, Any]:
    """``ceil(1.3 * p99)`` of reference completion lengths (tokenizer if given, else the approximation)."""
    lengths = [approx_token_count(r, tokenizer) for r in references]
    return {
        "budget": compute_token_budget(lengths, max_tokens=max_tokens),
        "p99": float(np.percentile(lengths, 99)),
        "n": len(lengths),
        "counter": "tokenizer" if tokenizer is not None else "approx_token_count",
    }


# --------------------------------------------------------------------------- chat rendering

PLAIN_TEMPLATE_TAGS = {"system": "<|system|>", "user": "<|user|>", "assistant": "<|assistant|>"}


def render_chat(tokenizer: Any, messages: Sequence[Mapping[str, str]], add_generation_prompt: bool = True) -> str:
    """Prompt string from chat messages: the tokenizer's chat template, or a plain tagged format.

    Qwen3 templates receive ``enable_thinking=False`` (non-thinking mode, as the spec requires).
    """
    template = getattr(tokenizer, "chat_template", None)
    if template:
        try:
            return tokenizer.apply_chat_template(
                list(messages), tokenize=False, add_generation_prompt=add_generation_prompt, enable_thinking=False
            )
        except TypeError:
            return tokenizer.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=add_generation_prompt)
    parts = [f"{PLAIN_TEMPLATE_TAGS[m['role']]}\n{m['content']}\n" for m in messages]
    if add_generation_prompt:
        parts.append(PLAIN_TEMPLATE_TAGS["assistant"] + "\n")
    return "".join(parts)


# --------------------------------------------------------------------------- HF generation


def default_device() -> str:
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(name_or_path: str, device: str | None = None, dtype: str = "auto"):
    """Load a causal LM and tokenizer with transformers (bf16 on CUDA, fp32 on CPU by default)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or default_device()
    tok = AutoTokenizer.from_pretrained(name_or_path)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    if dtype == "auto":
        model_dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    else:
        model_dtype = getattr(torch, dtype)
    try:
        model = AutoModelForCausalLM.from_pretrained(name_or_path, dtype=model_dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(name_or_path, torch_dtype=model_dtype)
    model.to(device)
    model.eval()
    return model, tok


class HFGenerator:
    """Batched left-padded generation with per-sample token counts, truncation flags, and latency."""

    def __init__(self, model: Any, tokenizer: Any, max_context: int | None = None) -> None:
        self.model = model
        self.tok = tokenizer
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        cfg = getattr(model, "config", None)
        ctx = max_context or getattr(cfg, "max_position_embeddings", None) or getattr(cfg, "n_positions", None) or 4096
        self.max_context = int(ctx)

    def generate(
        self,
        prompts: Sequence[str],
        max_new_tokens: int,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        num_samples: int = 1,
        seed: int = 0,
        batch_size: int = 4,
    ) -> list[list[dict[str, Any]]]:
        """Return, per prompt, ``num_samples`` dicts with ``text``, ``n_tokens``, ``truncated``, ``latency_s``.

        Prompts longer than ``max_context - max_new_tokens`` are left-truncated
        (the task input sits at the end); ``prompt_truncated`` records it.
        """
        import torch

        device = next(self.model.parameters()).device
        eos = self.tok.eos_token_id
        greedy = not temperature or temperature <= 0.0
        limit = max(8, self.max_context - max_new_tokens)
        out: list[list[dict[str, Any]]] = [[] for _ in prompts]
        self.tok.padding_side = "left"
        for s in range(num_samples if not greedy else 1):
            for b0 in range(0, len(prompts), batch_size):
                chunk = list(prompts[b0:b0 + batch_size])
                enc_ids = [self.tok.encode(p, add_special_tokens=False) for p in chunk]
                cut = [len(e) > limit for e in enc_ids]
                enc_ids = [e[-limit:] for e in enc_ids]
                width = max(len(e) for e in enc_ids)
                pad = self.tok.pad_token_id
                input_ids = torch.tensor([[pad] * (width - len(e)) + e for e in enc_ids], device=device)
                attn = torch.tensor([[0] * (width - len(e)) + [1] * len(e) for e in enc_ids], device=device)
                torch.manual_seed(seed * 1_000_003 + s * 7919 + b0)
                kw: dict[str, Any] = {"do_sample": False} if greedy else {"do_sample": True, "temperature": float(temperature), "top_p": float(top_p)}
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.no_grad():
                    gen = self.model.generate(
                        input_ids=input_ids,
                        attention_mask=attn,
                        max_new_tokens=int(max_new_tokens),
                        pad_token_id=pad,
                        eos_token_id=eos,
                        **kw,
                    )
                if device.type == "cuda":
                    torch.cuda.synchronize()
                dt = (time.perf_counter() - t0) / len(chunk)
                new = gen[:, width:].tolist()
                for j, ids in enumerate(new):
                    if eos in ids:
                        ids = ids[: ids.index(eos)]
                        hit_eos = True
                    else:
                        ids = [t for t in ids if t != pad] if pad != eos else ids
                        hit_eos = False
                    truncated = (not hit_eos) and len(ids) >= max_new_tokens
                    out[b0 + j].append(
                        {
                            "text": self.tok.decode(ids, skip_special_tokens=True),
                            "n_tokens": len(ids),
                            "truncated": truncated,
                            "prompt_truncated": cut[j],
                            "latency_s": dt,
                        }
                    )
        return out


def run_python_arm(
    rows: Sequence[Mapping[str, Any]], arm: str, solve: Callable[[Mapping[str, Any]], Any]
) -> list[dict[str, Any]]:
    """Run a CPU policy (oracle, teacher, heuristic) on rows; latency is measured per item."""
    out = []
    for row in rows:
        t0 = time.perf_counter()
        try:
            output = solve(row)
        except Exception as exc:  # noqa: BLE001 - a failing baseline scores zero, it does not stop the run
            output = f"baseline error: {exc!r}"
        dt = time.perf_counter() - t0
        out.append(eval_record(row, arm, output, latency_s=dt))
    return out


__all__ = [
    "HFGenerator",
    "bootstrap_ci",
    "default_device",
    "eval_record",
    "load_model",
    "mcnemar",
    "paired_bootstrap",
    "per_item_means",
    "render_chat",
    "run_python_arm",
    "score_output",
    "summarize",
    "summarize_with_subsets",
    "token_budget",
]
