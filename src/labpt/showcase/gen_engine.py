"""Fast batched generation for evals, baselines, and GRPO rollouts, with automatic fallback.

Engines (``--engine``):

- ``vllm``: vLLM offline engine (``vllm.LLM``) when it is importable and CUDA is
  available. Evals load the checkpoint directly. GRPO rollouts copy the current
  policy weights into the vLLM model before every rollout call.
- ``hf``: batched HuggingFace ``generate``. Every prompt x sample becomes one
  left-padded row; rows are sorted by prompt length and packed under a token
  budget, so a GRPO step samples all groups in a few calls instead of one call
  per prompt.
- ``auto``: ``vllm`` if available, else ``hf``.

Any engine error falls back to the existing path (``evaluation.HFGenerator`` for
evals, ``posttrain.rl_common.generate_rollouts`` for GRPO) and is reported in
``engine_status``.

GRPO rollouts return ``posttrain.rl_common.Rollout`` objects exactly like the
existing path: prompt ids (head-truncated to ``ROLLOUT_MAX_CONTEXT - max_new``),
completion ids up to and including the first eos, the completion mask, the
truncation flag, and per-token sampling logprobs (``gen_logprobs``, used by the
trainer only for importance-sampling correction). The HF engine records the
logprob of each sampled token under ``softmax(logits / T)`` with a logits
processor, so memory stays at one step of logits instead of
``output_scores`` for every step. With ``T = 1`` this equals the existing path.
"""

from __future__ import annotations

import importlib.util
import sys
import time
from collections.abc import Mapping, Sequence
from typing import Any

ENGINES = ("auto", "vllm", "hf")
CLI_ENGINES = (*ENGINES, "legacy")
DEFAULT_MAX_BATCH_TOKENS = 262_144
DEFAULT_MAX_BATCH_ROWS = 64

engine_status: dict[str, Any] = {"requested": None, "active": None, "fallbacks": []}


def vllm_available() -> bool:
    if importlib.util.find_spec("vllm") is None:
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:  # pragma: no cover - torch is a hard dependency elsewhere
        return False


def resolve_engine(name: str) -> str:
    """Concrete engine for ``name`` (``auto`` picks vllm when available)."""
    if name not in ENGINES:
        raise ValueError(f"engine must be one of {ENGINES}, got {name!r}")
    if name == "auto":
        return "vllm" if vllm_available() else "hf"
    if name == "vllm" and not vllm_available():
        _note_fallback("vllm", "hf", "vllm not importable or no CUDA device")
        return "hf"
    return name


def _note_fallback(src: str, dst: str, reason: str) -> None:
    engine_status["fallbacks"].append({"from": src, "to": dst, "reason": reason[:300]})
    print(f"[gen_engine] {src} -> {dst}: {reason[:300]}", file=sys.stderr, flush=True)


def _pack(lengths: Sequence[int], max_new: int, max_rows: int, max_tokens: int) -> list[list[int]]:
    """Indices sorted by length, packed so that rows * (width + max_new) <= max_tokens."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    batches: list[list[int]] = []
    cur: list[int] = []
    width = 0
    for i in order:
        w = max(width, lengths[i])
        if cur and (len(cur) >= max_rows or (len(cur) + 1) * (w + max_new) > max_tokens):
            batches.append(cur)
            cur, w = [], lengths[i]
        cur.append(i)
        width = w
    if cur:
        batches.append(cur)
    return batches


# --------------------------------------------------------------------------- HF batched core


class _SampledLogprobs:
    """Logits processor: applies 1/T and records the logprob of each sampled token.

    At step ``t`` the processor sees the token sampled at step ``t - 1`` as the
    last input id, so it gathers that token's logprob from the stored
    log-softmax of the previous step. ``finish`` gathers the final token.
    """

    def __init__(self, temperature: float) -> None:
        self.inv_t = 1.0 / float(temperature) if temperature and temperature > 0 else 1.0
        self.prev = None
        self.steps: list[Any] = []

    def __call__(self, input_ids, scores):
        import torch

        if self.prev is not None:
            self.steps.append(self.prev.gather(1, input_ids[:, -1:]).squeeze(1))
        scaled = scores * self.inv_t if self.inv_t != 1.0 else scores
        self.prev = torch.log_softmax(scaled.float(), dim=-1)
        return scaled

    def finish(self, sequences, width: int):
        import torch

        n_new = sequences.shape[1] - width
        if self.prev is not None and len(self.steps) < n_new:
            self.steps.append(self.prev.gather(1, sequences[:, -1:]).squeeze(1))
        self.prev = None
        if not self.steps:
            return torch.zeros((sequences.shape[0], 0))
        return torch.stack(self.steps, dim=1).cpu()


def hf_batched_generate(
    model: Any,
    tokenizer: Any,
    prompt_ids: Sequence[Sequence[int]],
    max_new: int,
    *,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: int = 0,
    want_logprobs: bool = False,
    max_batch_rows: int = DEFAULT_MAX_BATCH_ROWS,
    max_batch_tokens: int = DEFAULT_MAX_BATCH_TOKENS,
) -> list[dict[str, Any]]:
    """Generate one completion per row of ``prompt_ids``.

    Returns per row ``{"ids", "logprobs", "hit_eos", "latency_s"}``; ``ids`` stop
    after the first eos (kept) and contain no padding.
    """
    import torch
    from transformers import LogitsProcessorList

    device = next(model.parameters()).device
    eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
    greedy = not temperature or temperature <= 0.0
    out: list[dict[str, Any] | None] = [None] * len(prompt_ids)
    batches = _pack([len(p) for p in prompt_ids], max_new, max_batch_rows, max_batch_tokens)
    was_training = model.training
    model.eval()
    for b_i, idx in enumerate(batches):
        rows = [list(prompt_ids[i]) for i in idx]
        width = max(len(r) for r in rows)
        input_ids = torch.tensor([[pad] * (width - len(r)) + r for r in rows], dtype=torch.long, device=device)
        attn = torch.tensor([[0] * (width - len(r)) + [1] * len(r) for r in rows], dtype=torch.long, device=device)
        rec = _SampledLogprobs(temperature) if want_logprobs else None
        kw: dict[str, Any] = {"do_sample": False} if greedy else {"do_sample": True, "top_p": float(top_p)}
        if not greedy and rec is None:
            kw["temperature"] = float(temperature)  # same sampling settings as evaluation.HFGenerator
        elif not greedy:
            # As posttrain.rl_common: no top-k; the recorder applies 1/T so logprobs match the sampling distribution.
            kw.update(temperature=1.0, top_k=0)
        if rec is not None:
            kw["logits_processor"] = LogitsProcessorList([rec])
        torch.manual_seed(int(seed) * 1_000_003 + b_i)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            seqs = model.generate(input_ids=input_ids, attention_mask=attn, max_new_tokens=int(max_new),
                                  pad_token_id=pad, eos_token_id=eos, **kw)
        if hasattr(seqs, "sequences"):
            seqs = seqs.sequences
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / len(idx)
        lps = rec.finish(seqs, width) if rec is not None else None
        new = seqs[:, width:].tolist()
        for j, i in enumerate(idx):
            ids = new[j]
            lp = lps[j].tolist()[: len(ids)] if lps is not None else None
            # Padding is only appended after a row's eos, so cutting at the first eos removes all of it.
            # Sampled tokens that happen to equal the pad id are kept, so ids and logprobs stay aligned.
            hit = eos in ids
            if hit:
                cut = ids.index(eos) + 1
                ids = ids[:cut]
                lp = lp[:cut] if lp is not None else None
            out[i] = {"ids": ids, "logprobs": lp, "hit_eos": hit, "latency_s": dt}
    if was_training:
        model.train()
    return [o for o in out if o is not None]


# --------------------------------------------------------------------------- vLLM core


def merged_named_weights(model: Any) -> list[tuple[str, Any]]:
    """``(name, tensor)`` pairs in base-model naming; a peft model contributes merged LoRA weights."""
    if not hasattr(model, "peft_config"):
        return [(n, p.detach()) for n, p in model.named_parameters()]
    model.merge_adapter()
    try:
        out = []
        for n, p in model.get_base_model().named_parameters():
            if "lora_" in n:
                continue
            out.append((n.replace(".base_layer.", "."), p.detach().clone()))
        return out
    finally:
        model.unmerge_adapter()


class VLLMCore:
    """Thin wrapper over ``vllm.LLM`` taking token-id prompts; optional weight sync from a torch model."""

    def __init__(self, model_path: str, *, max_model_len: int | None = None, gpu_memory_utilization: float = 0.35,
                 dtype: str = "bfloat16", seed: int = 0, in_process: bool = False) -> None:
        if in_process:
            # Weight sync needs the model in this process (vLLM V1 otherwise runs the engine core in a subprocess).
            import os

            os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        from vllm import LLM

        kw: dict[str, Any] = {"model": model_path, "gpu_memory_utilization": gpu_memory_utilization, "dtype": dtype,
                              "seed": seed, "enable_prefix_caching": True}
        if max_model_len:
            kw["max_model_len"] = int(max_model_len)
        self.llm = LLM(**kw)

    def sync_weights(self, model: Any) -> None:
        """Copy the policy weights into the vLLM model (single-GPU, same process); LoRA is merged temporarily."""
        params = merged_named_weights(model)
        engine = self.llm.llm_engine
        for path in (
            lambda: engine.model_executor.driver_worker.model_runner.model,
            lambda: engine.model_executor.driver_worker.worker.model_runner.model,
            lambda: engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner.model,  # V1 in-process
        ):
            try:
                target = path()
            except AttributeError:
                continue
            target.load_weights(params)
            self._reset_cache()
            return
        # vLLM V1: run load_weights inside the worker through collective_rpc.
        def _load(worker: Any) -> None:
            worker.model_runner.model.load_weights(params)

        self.llm.collective_rpc(_load)
        self._reset_cache()

    def _reset_cache(self) -> None:
        reset = getattr(self.llm, "reset_prefix_cache", None)
        if reset is not None:
            reset()

    def generate(self, prompt_ids: Sequence[Sequence[int]], max_new: int, *, temperature: float, top_p: float = 1.0,
                 n: int = 1, seed: int = 0, want_logprobs: bool = False) -> list[list[dict[str, Any]]]:
        from vllm import SamplingParams

        greedy = not temperature or temperature <= 0.0
        sp = SamplingParams(n=1 if greedy else n, temperature=0.0 if greedy else float(temperature), top_p=float(top_p),
                            max_tokens=int(max_new), seed=int(seed), logprobs=0 if want_logprobs else None)
        try:
            from vllm.inputs import TokensPrompt

            prompts = [TokensPrompt(prompt_token_ids=list(p)) for p in prompt_ids]
        except ImportError:  # older vLLM
            prompts = [{"prompt_token_ids": list(p)} for p in prompt_ids]
        t0 = time.perf_counter()
        res = self.llm.generate(prompts, sp, use_tqdm=False)
        dt = (time.perf_counter() - t0) / max(1, len(prompt_ids) * sp.n)
        out: list[list[dict[str, Any]]] = []
        for r in res:
            samples = []
            for c in r.outputs:
                ids = list(c.token_ids)
                lp = None
                if want_logprobs and c.logprobs is not None:
                    lp = [float(d[t].logprob) if t in d else 0.0 for t, d in zip(ids, c.logprobs, strict=False)]
                samples.append({"ids": ids, "logprobs": lp, "hit_eos": c.finish_reason == "stop", "latency_s": dt})
            out.append(samples)
        return out


# --------------------------------------------------------------------------- eval / baseline generator


def load_for_engine(model_path: str, engine: str, *, device: str | None = None, dtype: str = "auto") -> tuple[Any, Any]:
    """``(model, tokenizer)``; with vLLM only the tokenizer is loaded (vLLM owns the weights)."""
    if engine != "legacy" and resolve_engine(engine) == "vllm":
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_path)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        return None, tok
    from .evaluation import load_model

    return load_model(model_path, device=device, dtype=dtype)



class FastGenerator:
    """Drop-in for ``evaluation.HFGenerator.generate`` with engine selection and fallback."""

    def __init__(self, model: Any, tokenizer: Any, *, engine: str = "auto", model_path: str | None = None,
                 max_context: int | None = None, max_batch_rows: int = DEFAULT_MAX_BATCH_ROWS,
                 max_batch_tokens: int = DEFAULT_MAX_BATCH_TOKENS, gpu_memory_utilization: float = 0.85) -> None:
        self.model, self.tok, self.model_path = model, tokenizer, model_path
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        cfg = getattr(model, "config", None) if model is not None else None
        self.max_context = int(max_context or getattr(cfg, "max_position_embeddings", None) or 32768)
        self.max_batch_rows, self.max_batch_tokens = max_batch_rows, max_batch_tokens
        self.engine = resolve_engine(engine)
        if self.engine == "vllm" and not model_path:
            _note_fallback("vllm", "hf", "no checkpoint path for vllm")
            self.engine = "hf"
        engine_status.update(requested=engine, active=self.engine)
        self.core: VLLMCore | None = None
        if self.engine == "vllm":
            try:
                self.core = VLLMCore(str(model_path), max_model_len=max_context, gpu_memory_utilization=gpu_memory_utilization)
            except Exception as exc:  # noqa: BLE001 - any vLLM start-up failure falls back
                _note_fallback("vllm", "hf", repr(exc))
                self.engine = "hf"
                engine_status["active"] = "hf"

    def _ensure_model(self) -> None:
        if self.model is None:
            from .evaluation import load_model

            self.model, self.tok = load_model(str(self.model_path))

    def generate(self, prompts: Sequence[str], max_new_tokens: int, *, temperature: float = 0.0, top_p: float = 1.0,
                 num_samples: int = 1, seed: int = 0, batch_size: int = 4) -> list[list[dict[str, Any]]]:
        greedy = not temperature or temperature <= 0.0
        k = 1 if greedy else max(1, int(num_samples))
        limit = max(8, self.max_context - int(max_new_tokens))
        enc = [self.tok.encode(p, add_special_tokens=False) for p in prompts]
        cut = [len(e) > limit for e in enc]
        enc = [e[-limit:] for e in enc]
        try:
            if self.engine == "vllm" and self.core is not None:
                raw = self.core.generate(enc, max_new_tokens, temperature=temperature, top_p=top_p, n=k, seed=seed)
            else:
                self._ensure_model()
                flat = [e for e in enc for _ in range(k)]
                res = hf_batched_generate(self.model, self.tok, flat, max_new_tokens, temperature=temperature, top_p=top_p,
                                          seed=seed, max_batch_rows=max(batch_size, self.max_batch_rows),
                                          max_batch_tokens=self.max_batch_tokens)
                raw = [res[i * k:(i + 1) * k] for i in range(len(enc))]
        except Exception as exc:  # noqa: BLE001 - fall back to the existing generator
            _note_fallback(self.engine, "legacy_hf", repr(exc))
            engine_status["active"] = "legacy_hf"
            self._ensure_model()
            from .evaluation import HFGenerator

            return HFGenerator(self.model, self.tok, max_context=self.max_context).generate(
                prompts, max_new_tokens, temperature=temperature, top_p=top_p, num_samples=num_samples, seed=seed,
                batch_size=batch_size)
        eos = self.tok.eos_token_id
        out: list[list[dict[str, Any]]] = []
        for i, samples in enumerate(raw):
            row = []
            for s in samples:
                ids = [t for t in s["ids"] if t != eos]
                row.append({"text": self.tok.decode(ids, skip_special_tokens=True), "n_tokens": len(ids),
                            "truncated": (not s["hit_eos"]) and len(ids) >= max_new_tokens,
                            "prompt_truncated": cut[i], "latency_s": s["latency_s"]})
            out.append(row)
        return out


# --------------------------------------------------------------------------- GRPO rollouts


class RolloutEngine:
    """``generate_rollouts`` replacement for ``posttrain.grpo`` (same signature and return type)."""

    def __init__(self, engine: str = "auto", *, model_path: str | None = None, max_batch_rows: int = DEFAULT_MAX_BATCH_ROWS,
                 max_batch_tokens: int = DEFAULT_MAX_BATCH_TOKENS, gpu_memory_utilization: float = 0.35,
                 max_model_len: int | None = None) -> None:
        self.engine = resolve_engine(engine)
        if self.engine == "vllm" and not model_path:
            _note_fallback("vllm", "hf", "no checkpoint path for vllm")
            self.engine = "hf"
        self.model_path = model_path
        self.max_batch_rows, self.max_batch_tokens = max_batch_rows, max_batch_tokens
        self.gpu_mem, self.max_model_len = gpu_memory_utilization, max_model_len
        self.core: VLLMCore | None = None
        self.calls = 0
        engine_status.update(requested=engine, active=self.engine)

    def _fallback(self, reason: str) -> None:
        nxt = "hf" if self.engine == "vllm" else "legacy"
        _note_fallback(self.engine, nxt, reason)
        self.engine = nxt
        engine_status["active"] = nxt

    def __call__(self, model, tokenizer, prompts, metas, group_size, max_new, temperature, seed, *, batched_group: bool = False):
        import posttrain.rl_common as rl
        from posttrain.batching import model_max_length

        self.calls += 1
        if self.engine == "legacy":
            return rl.generate_rollouts(model, tokenizer, prompts, metas, group_size, max_new, temperature, seed,
                                        batched_group=batched_group)
        max_ctx = min(model_max_length(model, tokenizer), rl.ROLLOUT_MAX_CONTEXT)
        max_prompt = max_ctx - int(max_new)
        if max_prompt < 2:
            raise ValueError("context window is too small for the requested completion length")
        enc = []
        for p in prompts:
            ids = tokenizer.encode(p, add_special_tokens=False)[:max_prompt]
            enc.append(ids or [tokenizer.eos_token_id])
        try:
            if self.engine == "vllm":
                if self.core is None:
                    self.core = VLLMCore(str(self.model_path), max_model_len=self.max_model_len or max_ctx,
                                         gpu_memory_utilization=self.gpu_mem, seed=int(seed), in_process=True)
                self.core.sync_weights(model)
                per_prompt = self.core.generate(enc, max_new, temperature=temperature, n=group_size, seed=seed, want_logprobs=True)
            else:
                flat = [e for e in enc for _ in range(group_size)]
                res = hf_batched_generate(model, tokenizer, flat, max_new, temperature=temperature, seed=seed, want_logprobs=True,
                                          max_batch_rows=self.max_batch_rows, max_batch_tokens=self.max_batch_tokens)
                per_prompt = [res[i * group_size:(i + 1) * group_size] for i in range(len(enc))]
        except Exception as exc:  # noqa: BLE001 - any engine failure falls back to the next engine
            self._fallback(repr(exc))
            return self(model, tokenizer, prompts, metas, group_size, max_new, temperature, seed, batched_group=batched_group)
        return build_rollouts(tokenizer, prompts, metas, enc, per_prompt, max_new)


def build_rollouts(tokenizer: Any, prompts: Sequence[str], metas: Sequence[Mapping[str, Any]] | None,
                   enc: Sequence[Sequence[int]], per_prompt: Sequence[Sequence[Mapping[str, Any]]], max_new: int) -> list[Any]:
    """``Rollout`` objects in the same layout as ``posttrain.rl_common.generate_rollouts``."""
    from posttrain.rl_common import Rollout

    eos = tokenizer.eos_token_id
    rows = []
    for p_index, (prompt, prompt_ids, samples) in enumerate(zip(prompts, enc, per_prompt, strict=True)):
        meta = metas[p_index] if metas else {}
        for s in samples:
            new_ids, new_lps, hit = list(s["ids"]), s.get("logprobs"), bool(s["hit_eos"])
            if eos in new_ids:
                cut = new_ids.index(eos) + 1
                new_ids, hit = new_ids[:cut], True
                new_lps = new_lps[:cut] if new_lps is not None else None
            if not new_ids:
                new_ids, new_lps, hit = [eos], None, True
            if new_lps is not None and len(new_lps) != len(new_ids):
                new_lps = None
            rows.append(Rollout(
                prompt=prompt, completion=tokenizer.decode(new_ids, skip_special_tokens=True), meta=dict(meta),
                group_id=p_index, input_ids=list(prompt_ids) + new_ids,
                completion_mask=[0] * len(prompt_ids) + [1] * len(new_ids),
                truncated=(not hit) and len(new_ids) >= max_new, gen_logprobs=new_lps,
            ))
    return rows


def install_rollout_engine(engine: str, **kw: Any) -> RolloutEngine:
    """Patch ``posttrain.grpo.generate_rollouts`` with a ``RolloutEngine`` (before telemetry wraps it)."""
    import posttrain.grpo as g

    eng = RolloutEngine(engine, **kw)
    g.generate_rollouts = eng
    return eng
