"""Mixed-policy GRPO groups with verified off-policy traces (LUFFY-style, #79).

On Qwen3-1.7B cold start, true-reward GSPO (0.2317) does not beat the
format-only control (0.2349) on BioProBench, and most on-policy groups carry
no reward variance (the committed exp18 logs give a mean zero-variance group
fraction of about 0.68 to 0.75 per seed for `gspo_true`; see
`scripts/posttrain/summarize_zero_variance.py`). LUFFY (Yan et al. 2025,
arXiv:2504.14945) puts one verified off-policy trace into each group so a
group almost always has a correct member.

This module is a standalone trainer so `posttrain/grpo.py` stays untouched:

  * off-policy sources, both checked against the bioenvs verifier on *train*
    rows only:
      - `gold_traces`: BioProBench train answers rendered in the answer-tag
        format (PQA, ORD, ERR);
      - `load_teacher_traces`: a JSONL of teacher completions
        (`{"id": ..., "completion": ...}`), kept only if they score at least
        `threshold` (default 1.0).
  * group construction: `group_size - n_off_policy` on-policy samples plus
    `n_off_policy` trace rows; advantages are standardized over the mixed
    group.
  * loss (`mixed_policy_loss`): on-policy tokens use the usual clipped ratio;
    off-policy tokens use LUFFY's policy shaping `f(p) = p / (p + gamma)`
    (gamma = 0.1) on the current token probability, with the behaviour
    probability set to 1 (the trace has no behaviour logprobs) and no
    clipping. The frozen-reference k3 KL anchor (coefficient 0.01) is kept on
    every token, unlike LUFFY, which drops KL.
  * logging: per-step zero-variance group fraction both for the on-policy
    members alone and for the mixed group, so the arms can be compared on the
    same metric.

LAB-Bench is never used here. Training rows come only from the BioProBench
train split; `assert_train_only` refuses anything else.

    python -m posttrain.mixed_policy --smoke
    python -m posttrain.mixed_policy --model Qwen/Qwen3-1.7B --lora --steps 30 --prompts-per-step 6 \\
        --group-size 6 --tasks pqa ord err --seed 0 --source gold --eval --output outputs/mixed_seed0.json
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
from pathlib import Path
from typing import Any, Sequence

import torch

from posttrain.batching import (
    clone_frozen,
    encode_example,
    forward_logprobs,
    frozen_logprobs,
    model_device,
    model_max_length,
)
from posttrain.kl import kl_k3, warn_if_kl_disabled
from posttrain.losses import reduce_token_values
from posttrain.rl_common import Rollout, collate_rollouts, generate_rollouts

LUFFY_GAMMA = 0.1
DEFAULT_KL_COEF = 0.01


# ----------------------------------------------------------------------------- traces


def assert_train_only(env) -> None:
    if getattr(env, "split", None) != "train":
        raise ValueError(f"off-policy traces must come from the train split, got split={getattr(env, 'split', None)!r}")


def gold_completion(task: str, info: dict[str, Any]) -> str | None:
    """Render a BioProBench train answer in the answer-tag format the checker expects."""
    if task == "pqa":
        return f"[ANSWER_START]{info['answer']} & 100[ANSWER_END]"
    if task == "ord":
        return f"[ANSWER_START]{info['gold']}[ANSWER_END]"
    if task == "err":
        if str(info.get("is_correct")) == "True":
            return "[ANSWER_START]True[ANSWER_END]"
        return f"[ANSWER_START]False || {info['gold']}[ANSWER_END]"
    return None


def gold_traces(env, *, threshold: float = 1.0) -> dict[str, str]:
    """Train answers that score at least `threshold` under `env.score`."""
    assert_train_only(env)
    out: dict[str, str] = {}
    for i in range(len(env)):
        s = env.sample(i)
        comp = gold_completion(env.name, s.info)
        if comp is not None and env.score(s, comp).value >= threshold:
            out[s.id] = comp
    return out


def load_teacher_traces(path: str | Path, env, *, threshold: float = 1.0) -> dict[str, str]:
    """Teacher completions keyed by sample id, filtered by the checker on train rows."""
    assert_train_only(env)
    by_id = {env.sample(i).id: env.sample(i) for i in range(len(env))}
    out: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        s = by_id.get(str(row.get("id")))
        if s is None or str(row.get("id")) in out:
            continue
        comp = str(row.get("completion", ""))
        if env.score(s, comp).value >= threshold:
            out[s.id] = comp
    return out


def make_trace_rollout(
    tokenizer, prompt: str, completion: str, meta: dict, group_id: int, *, max_length: int
) -> Rollout:
    ids, mask = encode_example(tokenizer, prompt, completion, max_length)
    return Rollout(
        prompt=prompt,
        completion=completion,
        meta={**meta, "off_policy": True},
        group_id=group_id,
        input_ids=ids,
        completion_mask=mask,
        truncated=False,
        gen_logprobs=None,
    )


# ----------------------------------------------------------------------------- loss


def policy_shaping(p: torch.Tensor, gamma: float = LUFFY_GAMMA) -> torch.Tensor:
    """LUFFY f(p) = p / (p + gamma). Its gradient boosts low-probability tokens of the trace."""
    return p / (p + gamma)


def group_advantages(rewards: Sequence[float], groups: Sequence[int], eps: float = 1e-6) -> torch.Tensor:
    """GRPO advantage: (r - group mean) / (group std + eps). Zero-variance groups get 0."""
    r = torch.tensor(list(rewards), dtype=torch.float32)
    g = torch.tensor(list(groups), dtype=torch.long)
    adv = torch.zeros_like(r)
    for gid in g.unique().tolist():
        m = g == gid
        vals = r[m]
        std = vals.std(unbiased=False)
        adv[m] = 0.0 if float(std) < eps else (vals - vals.mean()) / (std + eps)
    return adv


def zero_variance_fraction(rewards: Sequence[float], groups: Sequence[int]) -> float:
    by: dict[int, list[float]] = {}
    for r, g in zip(rewards, groups):
        by.setdefault(int(g), []).append(float(r))
    if not by:
        return 0.0
    return sum(1 for v in by.values() if max(v) == min(v)) / len(by)


def mixed_policy_loss(
    logp: torch.Tensor,
    logp_old: torch.Tensor,
    logp_ref: torch.Tensor,
    advantage: torch.Tensor,
    mask: torch.Tensor,
    off_policy: torch.Tensor,
    *,
    eps_low: float = 0.2,
    eps_high: float = 0.2,
    kl_coef: float = DEFAULT_KL_COEF,
    gamma: float = LUFFY_GAMMA,
    token_level: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Clipped surrogate on on-policy rows, shaped unclipped surrogate on off-policy rows, plus k3 KL.

    Shapes: logp/logp_old/logp_ref/mask [B, T]; advantage [B]; off_policy [B] bool.
    """
    adv = advantage.to(logp.dtype).unsqueeze(-1)
    off = off_policy.to(torch.bool).unsqueeze(-1)
    ratio = torch.exp(logp - logp_old.detach())
    clipped = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
    on_obj = torch.minimum(ratio * adv, clipped * adv)
    # Behaviour probability of an off-policy token is treated as 1, so the ratio is p itself.
    off_obj = policy_shaping(torch.exp(logp), gamma) * adv
    obj = torch.where(off, off_obj, on_obj)
    kl = kl_k3(logp, logp_ref.detach())
    per_token = -obj + float(kl_coef) * kl
    loss = reduce_token_values(per_token, mask, token_level)
    m = mask.to(logp.dtype)
    with torch.no_grad():
        off_m = m * off.to(m.dtype)
        stats = {
            "kl": float((kl * m).sum() / m.sum().clamp(min=1.0)),
            "off_policy_token_frac": float(off_m.sum() / m.sum().clamp(min=1.0)),
            "off_policy_mean_prob": float((torch.exp(logp) * off_m).sum() / off_m.sum().clamp(min=1.0)),
        }
    return loss, stats


# ----------------------------------------------------------------------------- trainer


def _pick_prompts(envs: dict[str, Any], n: int, rng: random.Random, step: int) -> list[tuple[str, Any]]:
    names = sorted(envs)
    out = []
    for p in range(n):
        task = names[(step * n + p) % len(names)]
        env = envs[task]
        out.append((task, env.sample(rng.randrange(len(env)))))
    return out


def train_mixed_policy(
    envs: dict[str, Any],
    *,
    model,
    tokenizer,
    reference=None,
    traces: dict[str, dict[str, str]] | None = None,
    n_off_policy: int = 1,
    steps: int = 30,
    prompts_per_step: int = 6,
    group_size: int = 6,
    max_new_tokens: int = 192,
    temperature: float = 1.0,
    lr: float = 2e-5,
    kl_coef: float = DEFAULT_KL_COEF,
    gamma: float = LUFFY_GAMMA,
    eps_low: float = 0.2,
    eps_high: float = 0.2,
    token_level: bool = False,
    chat_format=None,
    seed: int = 0,
) -> dict[str, Any]:
    """One policy update per step. `n_off_policy=0` gives the plain on-policy GRPO arm.

    `envs` maps task name to a train-split bioenvs env. The training reward is
    `env.reward` (so `reward_mode="format"` gives the format-only control);
    `env.score` is logged as the true reward.
    """
    for env in envs.values():
        assert_train_only(env)
    if n_off_policy < 0 or n_off_policy >= group_size:
        raise ValueError("need 0 <= n_off_policy < group_size")
    warn_if_kl_disabled(kl_coef, "mixed_policy")
    traces = traces or {}
    if reference is None:
        reference = clone_frozen(model)
    dev = model_device(model)
    max_len = model_max_length(model, tokenizer)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    rng = random.Random(seed)
    history: list[dict[str, Any]] = []
    fmt = chat_format or (lambda s: s)

    for step in range(steps):
        picked = _pick_prompts(envs, prompts_per_step, rng, step)
        prompts = [fmt(s.prompt) for _, s in picked]
        metas = [{"task": t, "id": s.id} for t, s in picked]
        n_on = group_size - n_off_policy
        rows = generate_rollouts(
            model, tokenizer, prompts, metas, n_on, max_new_tokens, temperature, seed * 100_003 + step
        )
        n_injected = 0
        if n_off_policy:
            for gid, (task, s) in enumerate(picked):
                trace = traces.get(task, {}).get(s.id)
                if trace is None:
                    continue
                for _ in range(n_off_policy):
                    rows.append(make_trace_rollout(tokenizer, prompts[gid], trace, metas[gid], gid, max_length=max_len))
                    n_injected += 1
        for r in rows:
            task, s = picked[r.group_id]
            env = envs[task]
            r.reward = float(env.reward(s, r.completion).value)
            r.gold = float(env.score(s, r.completion).value)
        rewards = [r.reward for r in rows]
        groups = [r.group_id for r in rows]
        on_rows = [r for r in rows if not r.meta.get("off_policy")]
        adv = group_advantages(rewards, groups).to(dev)
        off_flags = torch.tensor([bool(r.meta.get("off_policy")) for r in rows], device=dev)

        batch = collate_rollouts(tokenizer, rows, device=dev)
        logp_old, _ = frozen_logprobs(model, batch)
        logp_ref, _ = frozen_logprobs(reference, batch)
        model.train()
        _, logp, mask = forward_logprobs(model, batch)
        loss, stats = mixed_policy_loss(
            logp, logp_old, logp_ref, adv, mask, off_flags,
            eps_low=eps_low, eps_high=eps_high, kl_coef=kl_coef, gamma=gamma, token_level=token_level,
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        history.append({
            "step": step,
            "loss": round(float(loss.detach()), 6),
            "reward_mean": round(st.mean(rewards), 6),
            "gold_on_policy_mean": round(st.mean([r.gold for r in on_rows]), 6) if on_rows else None,
            "zero_variance_on_policy": round(
                zero_variance_fraction([r.reward for r in on_rows], [r.group_id for r in on_rows]), 6
            ),
            "zero_variance_mixed": round(zero_variance_fraction(rewards, groups), 6),
            "n_off_policy_rows": n_injected,
            **{k: round(v, 6) for k, v in stats.items()},
        })
    def _mean(key: str) -> float | None:
        return round(st.mean(h[key] for h in history), 6) if history else None

    return {
        "history": history,
        "zero_variance_on_policy_mean": _mean("zero_variance_on_policy"),
        "zero_variance_mixed_mean": _mean("zero_variance_mixed"),
        "model": model,
    }


# ----------------------------------------------------------------------------- CLI


def _build_envs(tasks: Sequence[str], *, seed: int, reward_mode: str) -> dict[str, Any]:
    from bioenvs import make_env

    return {t: make_env(t, split="train", seed=seed, reward_version="v3", reward_mode=reward_mode) for t in tasks}


def smoke(seed: int = 0) -> dict[str, Any]:
    from posttrain.tiny import build_tiny_lm

    model, tok = build_tiny_lm(seed=seed, n_positions=1024)
    envs = _build_envs(["pqa", "ord"], seed=seed, reward_mode="true")
    for env in envs.values():
        env.rows = env.rows[:8]
    traces = {t: gold_traces(e) for t, e in envs.items()}
    out = train_mixed_policy(
        envs, model=model, tokenizer=tok, traces=traces, steps=2, prompts_per_step=2,
        group_size=3, max_new_tokens=8, lr=1e-3, seed=seed,
    )
    print(json.dumps({k: v for k, v in out.items() if k != "model"}, indent=2))
    return out


def main(argv: list[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description="Mixed-policy GRPO with verified off-policy traces (LUFFY-style).")
    ap.add_argument("--smoke", action="store_true", help="tiny in-memory model, 2 steps, CPU")
    ap.add_argument("--model", default=None)
    ap.add_argument("--lora", action="store_true")
    ap.add_argument("--tasks", nargs="+", default=["pqa", "ord", "err"])
    ap.add_argument("--source", choices=["gold", "teacher", "none"], default="gold")
    ap.add_argument("--teacher-traces", default=None, help="JSONL with id/completion per train row and task")
    ap.add_argument("--reward-mode", default="true", choices=["true", "format", "random"])
    ap.add_argument("--n-off-policy", type=int, default=1)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--prompts-per-step", type=int, default=6)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--max-new-tokens", type=int, default=192)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--kl-coef", type=float, default=DEFAULT_KL_COEF)
    ap.add_argument("--gamma", type=float, default=LUFFY_GAMMA)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval", action="store_true", help="BioProBench test + LAB-Bench transfer after training")
    ap.add_argument("--output", default=None)
    args = ap.parse_args(argv)
    if args.smoke or not args.model:
        return smoke(args.seed)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    from posttrain.batching import maybe_lora
    from posttrain.gpu_eval import format_chat_prompt

    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    if torch.cuda.is_available():
        base = base.cuda()
    # The frozen reference is the starting checkpoint (the SFT anchor when an SFT model is passed).
    reference = clone_frozen(base)
    model = maybe_lora(base, args.lora, r=16, lora_alpha=32)
    envs = _build_envs(args.tasks, seed=args.seed, reward_mode=args.reward_mode)
    traces: dict[str, dict[str, str]] = {}
    if args.source == "gold":
        traces = {t: gold_traces(e) for t, e in envs.items()}
    elif args.source == "teacher":
        if not args.teacher_traces:
            raise SystemExit("--source teacher needs --teacher-traces")
        traces = {t: load_teacher_traces(args.teacher_traces, e) for t, e in envs.items()}
    n_off = 0 if args.source == "none" else args.n_off_policy
    out = train_mixed_policy(
        envs, model=model, tokenizer=tok, reference=reference, traces=traces, n_off_policy=n_off,
        steps=args.steps, prompts_per_step=args.prompts_per_step, group_size=args.group_size,
        max_new_tokens=args.max_new_tokens, lr=args.lr, kl_coef=args.kl_coef, gamma=args.gamma,
        chat_format=lambda s: format_chat_prompt(tok, s, enable_thinking=False), seed=args.seed,
    )
    report: dict[str, Any] = {
        "config": {k: v for k, v in vars(args).items()},
        "n_traces": {t: len(v) for t, v in traces.items()},
        "history": out["history"],
        "zero_variance_on_policy_mean": out["zero_variance_on_policy_mean"],
        "zero_variance_mixed_mean": out["zero_variance_mixed_mean"],
    }
    if args.eval:
        from posttrain.gpu_eval import evaluate_bioprobench_test, evaluate_labbench_transfer

        model.eval()
        report["bioprobench_test"] = evaluate_bioprobench_test(model, tok, tasks=tuple(args.tasks), seed=args.seed)
        report["labbench_transfer"] = evaluate_labbench_transfer(model, tok, seed=args.seed)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    main()
