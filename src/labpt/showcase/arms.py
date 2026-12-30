"""Baseline arms shared by run_baselines, eval, demo, and the headroom gate.

CPU arms receive only the public view of a row (``public_row``) except the
oracle and the parse-free upper bound, which are labeled as such. LLM arms
render the same chat prompt (system prompt + schema, optional few-shot from
train_sft, then the task) and decode with the same per-skill token budget.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .evaluation import HFGenerator, eval_record, render_chat, token_budget
from .prompts import format_prompt, select_few_shot

# kind: oracle (uses hidden truth), oracle_like (uses gold intent; an upper bound, not a policy),
# reference (the SFT target; for skill 3 the teacher output kept only if the verifier scores it well),
# teacher (search over public inputs), heuristic (cheap public-input policy).
PUBLIC_KEYS = ("id", "skill", "split", "seed", "index", "input")


def public_row(row: Mapping[str, Any]) -> dict[str, Any]:
    return {k: row[k] for k in PUBLIC_KEYS if k in row}


def _oracle(row: Mapping[str, Any]) -> Any:
    return row["oracle_output"]


def _reference(row: Mapping[str, Any]) -> Any:
    return row["sft_target"]


def cpu_arms(skill: str) -> dict[str, tuple[str, Callable[[Mapping[str, Any]], Any]]]:
    """``{arm: (kind, solve(row))}`` for ``skill``."""
    arms: dict[str, tuple[str, Callable[[Mapping[str, Any]], Any]]] = {"oracle": ("oracle", _oracle)}
    if skill == "protocol":
        from .skill1_protocol import heuristic_oracle_intent, heuristic_solve

        arms["heuristic_regex"] = ("heuristic", lambda r: heuristic_solve(public_row(r)))
        arms["parse_free_upper_bound"] = ("oracle_like", heuristic_oracle_intent)
    elif skill == "recovery":
        from .skill2_recovery import heuristic_solve, teacher_solve

        arms["teacher_search"] = ("teacher", lambda r: teacher_solve(public_row(r)))
        arms["heuristic_threshold"] = ("heuristic", lambda r: heuristic_solve(public_row(r)))
    elif skill == "design":
        from .skill3_design import gp_ei_baseline, naive_grid_baseline, public_item, repeat_incumbent_baseline, solve_teacher

        arms["sft_reference"] = ("reference", _reference)
        arms["teacher_laplace"] = ("teacher", lambda r: solve_teacher(public_item(r)))
        arms["gp_ei"] = ("heuristic", lambda r: gp_ei_baseline(public_item(r)))
        arms["naive_grid"] = ("heuristic", lambda r: naive_grid_baseline(public_item(r)))
        arms["repeat_incumbent"] = ("heuristic", lambda r: repeat_incumbent_baseline(public_item(r)))
    else:
        raise ValueError(f"unknown skill {skill!r}")
    return arms


def run_cpu_arm_item(task: tuple[str, str, Mapping[str, Any]]) -> dict[str, Any]:
    """Picklable worker: ``(skill, arm, row) -> eval record``."""
    skill, arm, row = task
    _kind, solve = cpu_arms(skill)[arm]
    t0 = time.perf_counter()
    try:
        output = solve(row)
    except Exception as exc:  # noqa: BLE001 - a failing baseline scores zero
        output = f"baseline error: {exc!r}"
    return eval_record(row, arm, output, latency_s=time.perf_counter() - t0)


# --------------------------------------------------------------------------- token budgets


def skill_token_budget(train_rows: Sequence[Mapping[str, Any]], tokenizer: Any | None = None, max_tokens: int = 4096) -> dict[str, Any]:
    """``ceil(1.3 * p99)`` of the train_sft reference completions (tokenizer if given)."""
    refs = [r["reference"] for r in train_rows]
    return token_budget(refs, tokenizer, max_tokens=max_tokens)


# --------------------------------------------------------------------------- LLM arms


def build_prompts(
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    few_shot: int = 0,
    few_shot_mode: str = "fixed",
    train_pool: Sequence[Mapping[str, Any]] = (),
) -> list[str]:
    prompts = []
    for row in rows:
        shots = select_few_shot(train_pool, row, mode=few_shot_mode, k=few_shot) if few_shot else []
        messages = format_prompt(row, shots) if shots else (row.get("messages") or format_prompt(row))
        prompts.append(render_chat(tokenizer, messages))
    return prompts


def run_llm_arm(
    model: Any,
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    arm: str,
    max_new_tokens: int,
    *,
    few_shot: int = 0,
    few_shot_mode: str = "fixed",
    train_pool: Sequence[Mapping[str, Any]] = (),
    temperature: float = 0.0,
    top_p: float = 1.0,
    num_samples: int = 1,
    seed: int = 0,
    batch_size: int = 4,
    max_context: int | None = None,
    engine: str = "auto",
    model_path: str | None = None,
) -> list[dict[str, Any]]:
    """Generate and score; ``engine`` is ``auto``/``vllm``/``hf`` (see ``gen_engine``) or ``legacy`` (HFGenerator)."""
    prompts = build_prompts(tokenizer, rows, few_shot, few_shot_mode, train_pool)
    if engine == "legacy":
        gen = HFGenerator(model, tokenizer, max_context=max_context)
    else:
        from .gen_engine import FastGenerator

        gen = FastGenerator(model, tokenizer, engine=engine, model_path=model_path, max_context=max_context)
    outs = gen.generate(prompts, max_new_tokens, temperature=temperature, top_p=top_p, num_samples=num_samples, seed=seed, batch_size=batch_size)
    records = []
    for row, samples in zip(rows, outs):
        for k, s in enumerate(samples):
            rec = eval_record(row, arm, s["text"], latency_s=s["latency_s"], truncated=s["truncated"], n_tokens=s["n_tokens"], sample=k)
            rec["prompt_truncated"] = s["prompt_truncated"]
            records.append(rec)
    return records


def write_records(path: str | Path, records: Sequence[Mapping[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, default=_json_default) + "\n")


def _json_default(v: Any) -> Any:
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if hasattr(v, "item"):
        return v.item()
    return str(v)


__all__ = [
    "PUBLIC_KEYS",
    "build_prompts",
    "cpu_arms",
    "public_row",
    "run_cpu_arm_item",
    "run_llm_arm",
    "skill_token_budget",
    "write_records",
]
