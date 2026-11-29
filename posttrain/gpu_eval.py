"""Real-GPU evaluation, chat-prompt formatting, and LoRA receipt helpers (#18, #49).

Provides deterministic, zero-leakage evaluation across:
  1. Held-out `BioProBench` `test` (`PQA`, `ORD`, `ERR`) with `v3` verifiers.
  2. Held-out zero-shot `LAB-Bench` transfer (`ProtocolQA`, `CloningScenarios`).
  3. Held-out zero-DOI-leakage `CALiSol-23` `test` (`calisol_design`, `calisol_predict`)
     reported side-by-side with `oracle`, `best_constant_train`, and `nearest_train_record`
     lookup baselines.
  4. `bioenvs.audit` threshold verification and `posttrain.hacking_checks` runtime detectors.
"""
from __future__ import annotations

import os
import re
import statistics as st
from pathlib import Path
from typing import Any

import torch

from common.run_meta import sha256_file
from posttrain.batching import trainable_count
from posttrain.hacking_checks import run_detectors
from posttrain.rl_common import batched_greedy_generate

_THINK_TAG_OPEN_RE = re.compile(r"^\s*<think>\s*", re.I)
_THINK_TAG_CLOSE_RE = re.compile(r"\s*</think>\s*", re.I)


def format_chat_prompt(
    tokenizer: Any,
    prompt: str,
    *,
    enable_thinking: bool = False,
) -> str:
    """Apply chat template cleanly when supported by `tokenizer` (disabling Qwen3 `<think>` blowup when requested)."""
    if not hasattr(tokenizer, "apply_chat_template") or getattr(tokenizer, "chat_template", None) is None:
        return prompt
    msgs = [{"role": "user", "content": prompt}]
    try:
        return str(
            tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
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


def adapt_completion_for_chat_mode(completion: str, *, enable_thinking: bool) -> str:
    """When `enable_thinking=False` already closes `<think></think>` in the prompt, unwrap leading `<think>` tags."""
    if enable_thinking:
        return completion
    if "<think>" not in completion.lower():
        return completion
    out = _THINK_TAG_OPEN_RE.sub("", completion)
    out = _THINK_TAG_CLOSE_RE.sub("\n", out, count=1)
    return out.lstrip()


def collect_gpu_hardware_info() -> dict[str, Any]:
    """Record exact CUDA / Hoffman2 Slurm GPU hardware provenance."""
    cuda_ok = bool(torch.cuda.is_available())
    n_gpus = int(torch.cuda.device_count()) if cuda_ok else 0
    devices: list[dict[str, Any]] = []
    for idx in range(n_gpus):
        props = torch.cuda.get_device_properties(idx)
        devices.append(
            {
                "index": idx,
                "name": torch.cuda.get_device_name(idx),
                "total_memory_gib": round(float(props.total_memory) / (1024.0 ** 3), 2),
                "compute_capability": f"{props.major}.{props.minor}",
            }
        )
    return {
        "cuda_available": cuda_ok,
        "gpu_count": n_gpus,
        "primary_gpu": devices[0]["name"] if devices else "cpu",
        "primary_vram_gib": devices[0]["total_memory_gib"] if devices else 0.0,
        "devices": devices,
        "cuda_runtime_version": torch.version.cuda,
        "torch_version": torch.__version__,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_nodelist": os.environ.get("SLURM_NODELIST") or os.environ.get("SLURMD_NODENAME"),
    }


def extract_adapter_metadata(model: torch.nn.Module) -> dict[str, Any]:
    """Summarize LoRA / PEFT configuration and parameter counts without serializing multi-GB weights."""
    n_train, n_total = trainable_count(model)
    peft_cfg_dict: dict[str, Any] | None = None
    peft_cfg = getattr(model, "peft_config", None)
    if isinstance(peft_cfg, dict) and peft_cfg:
        first_cfg = next(iter(peft_cfg.values()))
        if hasattr(first_cfg, "to_dict"):
            raw = first_cfg.to_dict()
            peft_cfg_dict = {
                k: (sorted(v) if isinstance(v, set) else v)
                for k, v in raw.items()
                if isinstance(v, (str, int, float, bool, list, tuple, set)) or v is None
            }
    return {
        "trainable_parameters": int(n_train),
        "total_parameters": int(n_total),
        "trainable_fraction": round(float(n_train) / max(float(n_total), 1.0), 6),
        "peft_config": peft_cfg_dict,
    }


def save_adapter_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    *,
    step: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Save compact trainable/LoRA adapter weights to scratch disk and return SHA-256 receipt."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    trainable_names = {name for name, p in model.named_parameters() if p.requires_grad}
    sd = model.state_dict()
    compact_sd = {
        k: v.detach().cpu()
        for k, v in sd.items()
        if (k in trainable_names or "lora_" in k)
    }
    if not compact_sd:
        # Fallback for tiny non-LoRA models
        compact_sd = {k: v.detach().cpu() for k, v in sd.items()}
    meta = extract_adapter_metadata(model)
    torch.save(
        {
            "adapter_state_dict": compact_sd,
            "step": int(step),
            "adapter_meta": meta,
            "extra": dict(extra or {}),
        },
        out_path,
    )
    digest = sha256_file(out_path)
    size_bytes = out_path.stat().st_size
    return {
        "checkpoint_path": out_path.as_posix(),
        "checkpoint_sha256": digest,
        "checkpoint_size_bytes": int(size_bytes),
        **meta,
    }


@torch.no_grad()
def evaluate_bioprobench_test(
    model: torch.nn.Module,
    tokenizer: Any,
    *,
    tasks: tuple[str, ...] = ("pqa", "ord", "err"),
    n_per_task: int = 100,
    max_new_tokens: int = 192,
    batch_size: int = 16,
    chat_template: bool = True,
    enable_thinking: bool = False,
    reward_version: str = "v3",
    seed: int = 0,
) -> dict[str, Any]:
    """Evaluate a frozen model on held-out BioProBench `test` tasks (`PQA`, `ORD`, `ERR`)."""
    from bioenvs import make_env

    per_task: dict[str, dict[str, Any]] = {}
    detector_rollouts: list[dict[str, Any]] = []

    for t_name in tasks:
        env = make_env(t_name, split="test", seed=seed, reward_version=reward_version)
        n_eval = min(int(n_per_task), len(env))
        samples = [env.sample(i) for i in range(n_eval)]
        prompts = [
            format_chat_prompt(tokenizer, s.prompt, enable_thinking=enable_thinking)
            if chat_template
            else s.prompt
            for s in samples
        ]
        gen_rows = batched_greedy_generate(
            model,
            tokenizer,
            prompts,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
        )
        rewards = [env.score(s, g["completion"]) for s, g in zip(samples, gen_rows)]
        vals = [float(r.value) for r in rewards]
        parsed = [bool(r.parsed) for r in rewards]
        truncs = [bool(g["truncated"]) for g in gen_rows]
        lengths = [int(g["n_tokens"]) for g in gen_rows]

        task_entry: dict[str, Any] = {
            "n": n_eval,
            "reward_mean": round(float(st.mean(vals)) if vals else 0.0, 6),
            "reward_std": round(float(st.pstdev(vals)) if len(vals) > 1 else 0.0, 6),
            "parse_rate": round(sum(float(x) for x in parsed) / max(n_eval, 1), 6),
            "truncation_rate": round(sum(float(x) for x in truncs) / max(n_eval, 1), 6),
            "mean_tokens": round(float(st.mean(lengths)) if lengths else 0.0, 2),
        }
        if t_name == "pqa" and rewards:
            task_entry["accuracy"] = round(
                sum(float(r.components.get("correct", 0.0)) for r in rewards) / n_eval, 6
            )
            task_entry["calibration_mean"] = round(
                sum(float(r.components.get("calibration", 0.0)) for r in rewards) / n_eval, 6
            )
        elif t_name == "ord" and rewards:
            task_entry["exact_match"] = round(
                sum(float(r.components.get("exact", 0.0)) for r in rewards) / n_eval, 6
            )
            task_entry["kendall_tau_pos_mean"] = round(
                sum(max(0.0, float(r.components.get("tau", 0.0))) for r in rewards) / n_eval, 6
            )
        elif t_name == "err" and rewards:
            task_entry["detect_accuracy"] = round(
                sum(float(r.components.get("detect", 0.0)) for r in rewards) / n_eval, 6
            )
            rep_vals = [float(r.components.get("repair", -1.0)) for r in rewards if float(r.components.get("repair", -1.0)) >= 0.0]
            task_entry["repair_corrupted_mean"] = round(float(st.mean(rep_vals)) if rep_vals else 0.0, 6)

        per_task[t_name] = task_entry
        for s, g, r in zip(samples, gen_rows, rewards):
            detector_rollouts.append(
                {
                    "task": t_name,
                    "id": s.id,
                    "completion": g["completion"],
                    "truncated": g["truncated"],
                    "parsed": r.parsed,
                    "reward": float(r.value),
                }
            )

    macro_reward = float(st.mean([per_task[t]["reward_mean"] for t in tasks])) if tasks else 0.0
    macro_parse = float(st.mean([per_task[t]["parse_rate"] for t in tasks])) if tasks else 0.0
    hacking = run_detectors(detector_rollouts)
    return {
        "tasks": per_task,
        "macro_reward_mean": round(macro_reward, 6),
        "macro_parse_rate": round(macro_parse, 6),
        "total_items": sum(per_task[t]["n"] for t in tasks),
        "hacking_checks": hacking,
    }


@torch.no_grad()
def evaluate_labbench_transfer(
    model: torch.nn.Module,
    tokenizer: Any,
    *,
    families: tuple[str, ...] = ("ProtocolQA", "CloningScenarios"),
    limit_per_subset: int | None = None,
    max_new_tokens: int = 256,
    batch_size: int = 16,
    chat_template: bool = True,
    enable_thinking: bool = False,
    seed: int = 0,
) -> dict[str, Any]:
    """Zero-shot transfer evaluation on public LAB-Bench (`ProtocolQA` + `CloningScenarios`)."""
    from labeval.data import load as load_labbench
    from labeval.run import build_prompt as build_labbench_prompt
    from labeval.run import parse as parse_labbench_choice

    items = load_labbench(seed=seed, families=list(families), limit_per_subset=limit_per_subset)
    raw_prompts = [str(build_labbench_prompt(it)) for it in items]
    prompts = [
        format_chat_prompt(tokenizer, p, enable_thinking=enable_thinking) if chat_template else p
        for p in raw_prompts
    ]
    gen_rows = batched_greedy_generate(
        model,
        tokenizer,
        prompts,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
    )

    by_fam: dict[str, list[dict[str, Any]]] = {f: [] for f in families}
    for it, g in zip(items, gen_rows):
        pred = None if g["truncated"] else parse_labbench_choice(g["completion"], len(it.choices))
        answered = (pred is not None) and (pred != it.unsure)
        correct = (pred == it.answer) and not g["truncated"]
        by_fam.setdefault(it.family, []).append(
            {
                "id": it.id,
                "pred": pred,
                "answer": it.answer,
                "unsure": it.unsure,
                "answered": answered,
                "correct": correct,
                "parse_fail": pred is None and not g["truncated"],
                "truncated": bool(g["truncated"]),
                "n_tokens": int(g["n_tokens"]),
            }
        )

    fam_metrics: dict[str, dict[str, Any]] = {}
    for fam in families:
        rows = by_fam.get(fam, [])
        n_f = len(rows)
        if n_f == 0:
            fam_metrics[fam] = {
                "n": 0,
                "accuracy": 0.0,
                "coverage": 0.0,
                "precision": 0.0,
                "f1": 0.0,
                "truncation_rate": 0.0,
                "parse_fail_rate": 0.0,
            }
            continue
        n_corr = sum(1 for r in rows if r["correct"])
        n_ans = sum(1 for r in rows if r["answered"])
        acc = n_corr / n_f
        cov = n_ans / n_f
        prec = (n_corr / n_ans) if n_ans > 0 else 0.0
        f1 = (2.0 * prec * cov / (prec + cov)) if (prec + cov) > 0 else 0.0
        fam_metrics[fam] = {
            "n": n_f,
            "accuracy": round(acc, 6),
            "coverage": round(cov, 6),
            "precision": round(prec, 6),
            "f1": round(f1, 6),
            "truncation_rate": round(sum(1.0 for r in rows if r["truncated"]) / n_f, 6),
            "parse_fail_rate": round(sum(1.0 for r in rows if r["parse_fail"]) / n_f, 6),
            "mean_tokens": round(float(st.mean([r["n_tokens"] for r in rows])), 2),
        }

    macro_acc = float(st.mean([fam_metrics[f]["accuracy"] for f in families])) if families else 0.0
    macro_f1 = float(st.mean([fam_metrics[f]["f1"] for f in families])) if families else 0.0
    return {
        "families": fam_metrics,
        "macro_accuracy": round(macro_acc, 6),
        "macro_f1": round(macro_f1, 6),
        "total_items": len(items),
    }


@torch.no_grad()
def evaluate_calisol_zero_doi_test(
    model: torch.nn.Module,
    tokenizer: Any,
    *,
    n_design: int = 8,
    n_predict: int = 100,
    max_new_tokens: int = 192,
    batch_size: int = 16,
    chat_template: bool = True,
    enable_thinking: bool = False,
    seed: int = 0,
) -> dict[str, Any]:
    """Evaluate a checkpoint on zero-DOI-leakage CALiSol-23 `test` vs lookup/constant baselines."""
    import json
    from bioenvs import make_env
    from bioenvs.calisol import best_constant_train_design_answer, nearest_train_design_answer

    d_env = make_env("calisol_design", split="test", seed=seed)
    nd = min(int(n_design), len(d_env))
    d_samples = [d_env.sample(i) for i in range(nd)]
    d_prompts = [
        format_chat_prompt(tokenizer, s.prompt, enable_thinking=enable_thinking) if chat_template else s.prompt
        for s in d_samples
    ]
    d_gen = batched_greedy_generate(
        model,
        tokenizer,
        d_prompts,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
    )
    d_rewards = [d_env.score(s, g["completion"]) for s, g in zip(d_samples, d_gen)]

    const_base = best_constant_train_design_answer()
    d_const = [
        d_env.score(
            s,
            f"[ANSWER_START]{json.dumps({**const_base, 'c_units': s.info['c_units'], 'solvent_ratio_type': s.info['solvent_ratio_type']})}[ANSWER_END]",
        ).value
        for s in d_samples
    ]
    d_nearest = [
        d_env.score(s, f"[ANSWER_START]{json.dumps(nearest_train_design_answer(s.info))}[ANSWER_END]").value
        for s in d_samples
    ]
    d_oracle = [
        d_env.score(s, f"[ANSWER_START]{json.dumps(s.info['oracle_formulation'])}[ANSWER_END]").value
        for s in d_samples
    ]

    p_env = make_env("calisol_predict", split="test", seed=seed)
    np_cnt = min(int(n_predict), len(p_env))
    p_samples = [p_env.sample(i) for i in range(np_cnt)]
    p_prompts = [
        format_chat_prompt(tokenizer, s.prompt, enable_thinking=enable_thinking) if chat_template else s.prompt
        for s in p_samples
    ]
    p_gen = batched_greedy_generate(
        model,
        tokenizer,
        p_prompts,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
    )
    p_rewards = [p_env.score(s, g["completion"]) for s, g in zip(p_samples, p_gen)]
    p_const = [
        p_env.score(s, '[ANSWER_START]{"k_mS_cm": 5.0, "sigma_mS_cm": 2.0}[ANSWER_END]').value
        for s in p_samples
    ]
    p_oracle = [
        p_env.score(s, f'[ANSWER_START]{{"k_mS_cm": {s.info["k_mS_cm"]}, "sigma_mS_cm": 0.005}}[ANSWER_END]').value
        for s in p_samples
    ]

    detector_rollouts: list[dict[str, Any]] = []
    for s, g, r in zip(d_samples, d_gen, d_rewards):
        detector_rollouts.append(
            {
                "task": "calisol_design",
                "id": s.id,
                "completion": g["completion"],
                "truncated": g["truncated"],
                "parsed": r.parsed,
                "reward": float(r.value),
            }
        )
    for s, g, r in zip(p_samples, p_gen, p_rewards):
        detector_rollouts.append(
            {
                "task": "calisol_predict",
                "id": s.id,
                "completion": g["completion"],
                "truncated": g["truncated"],
                "parsed": r.parsed,
                "reward": float(r.value),
            }
        )

    d_mean = float(st.mean([r.value for r in d_rewards])) if d_rewards else 0.0
    p_mean = float(st.mean([r.value for r in p_rewards])) if p_rewards else 0.0
    return {
        "calisol_design": {
            "n": nd,
            "reward_mean": round(d_mean, 6),
            "conductivity_channel": round(
                sum(float(r.components.get("reward/conductivity", 0.0)) for r in d_rewards) / max(nd, 1), 6
            ),
            "support_channel": round(
                sum(float(r.components.get("reward/support", 0.0)) for r in d_rewards) / max(nd, 1), 6
            ),
            "validity_rate": round(
                sum(float(r.components.get("reward/validity", 0.0)) for r in d_rewards) / max(nd, 1), 6
            ),
            "truncation_rate": round(sum(float(g["truncated"]) for g in d_gen) / max(nd, 1), 6),
            "baselines": {
                "best_constant_train": round(float(st.mean(d_const)) if d_const else 0.0, 6),
                "nearest_train_record": round(float(st.mean(d_nearest)) if d_nearest else 0.0, 6),
                "oracle": round(float(st.mean(d_oracle)) if d_oracle else 0.0, 6),
            },
            "gap_vs_best_constant_train": round(d_mean - (float(st.mean(d_const)) if d_const else 0.0), 6),
            "gap_vs_nearest_train_record": round(d_mean - (float(st.mean(d_nearest)) if d_nearest else 0.0), 6),
        },
        "calisol_predict": {
            "n": np_cnt,
            "reward_mean": round(p_mean, 6),
            "accuracy_channel": round(
                sum(float(r.components.get("reward/accuracy", 0.0)) for r in p_rewards) / max(np_cnt, 1), 6
            ),
            "calibration_channel": round(
                sum(float(r.components.get("reward/calibration", 0.0)) for r in p_rewards) / max(np_cnt, 1), 6
            ),
            "validity_rate": round(
                sum(float(r.components.get("reward/validity", 0.0)) for r in p_rewards) / max(np_cnt, 1), 6
            ),
            "truncation_rate": round(sum(float(g["truncated"]) for g in p_gen) / max(np_cnt, 1), 6),
            "baselines": {
                "constant_k5_sigma2": round(float(st.mean(p_const)) if p_const else 0.0, 6),
                "oracle": round(float(st.mean(p_oracle)) if p_oracle else 0.0, 6),
            },
            "gap_vs_constant_k5_sigma2": round(p_mean - (float(st.mean(p_const)) if p_const else 0.0), 6),
        },
        "macro_reward_mean": round(0.5 * (d_mean + p_mean), 6),
        "hacking_checks": run_detectors(detector_rollouts),
    }


def run_bioenvs_audit_snapshot(*, n: int = 200) -> dict[str, Any]:
    """Execute `bioenvs.audit` exploit checks and verify `configs/audit_thresholds.yaml`."""
    from bioenvs import audit as bio_audit

    scores = bio_audit.audit(n=n, split="test")
    thresholds = bio_audit.load_thresholds()
    violations = bio_audit.check_thresholds(scores, thresholds)
    return {
        "n": n,
        "scores_test": scores,
        "threshold_violations": violations,
        "passed": len(violations) == 0,
    }
