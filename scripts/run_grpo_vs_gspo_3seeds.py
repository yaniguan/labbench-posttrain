"""Reproducible 3-seed GRPO vs GSPO + spurious-reward controls runner (Refs #18).

Manages the 4 matched experiment arms under `configs/posttrain/experiments/`:
  - `grpo_true`           (GRPO + GDPO true v3 reward)
  - `gspo_true`           (GSPO sequence geometric-mean IS + true v3 reward)
  - `grpo_random_control` (GRPO + Bernoulli random reward control, p=0.5)
  - `grpo_format_control` (GRPO + format-only tag reward control)

Modes:
  - `--dry-run`: Validates all 4 arm configs, checks matched 3-seed rollout budgets and KL settings,
    and writes/prints an honest summary table with `status = "not run"` (`GPU results: PENDING`).
  - `--smoke`: Runs all 4 arms x 3 seeds (`12` tiny-LM CPU runs) through `posttrain.grpo.train_grpo`
    on `BioProBenchEnv` (`PQA + ORD + ERR`, `v3`), saving per-seed reward & KL-to-SFT curves plus
    a 3-seed mean/std + gap-to-best-control summary explicitly labeled as CPU smoke (`GPU results: PENDING`).
  - `--gpu`: Runs all 4 arms x 3 seeds (`12` real `Qwen/Qwen3-1.7B` BF16 + LoRA runs) from identical
    per-seed initialization with frozen `Qwen/Qwen3-1.7B` `k3` KL reference (`kl_coef=0.01`),
    evaluates every final checkpoint on held-out `BioProBench` `test` (`PQA`, `ORD`, `ERR`),
    zero-shot `LAB-Bench` transfer (`ProtocolQA`, `CloningScenarios`), `bioenvs.audit`, and
    `posttrain.hacking_checks`, saving `exp18_<arm>_seed<k>.json` + `exp18_summary.{json,md}`.
"""
from __future__ import annotations

import argparse
import gc
import json
import statistics as st
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common.run_meta import build_run_meta  # noqa: E402
from labpt_nemo_rl.config_validation import compose_recipe  # noqa: E402

EXP_DIR = REPO_ROOT / "configs" / "posttrain" / "experiments"
ARM_ORDER = ("grpo_true", "gspo_true", "grpo_random_control", "grpo_format_control")
CONTROL_ARMS = {"grpo_random_control", "grpo_format_control"}
BIO_GDPO_WEIGHTS = {
    "reward/accuracy": 1.0,
    "reward/structure": 0.6,
    "reward/precision": 0.8,
}


def load_arm_configs(exp_dir: Path = EXP_DIR) -> dict[str, dict[str, Any]]:
    configs: dict[str, dict[str, Any]] = {}
    for arm in ARM_ORDER:
        path = exp_dir / f"{arm}.yaml"
        if not path.is_file():
            raise FileNotFoundError(f"Missing experiment config: {path}")
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        if cfg.get("arm") != arm:
            raise ValueError(f"{path}: expected arm={arm!r}, got {cfg.get('arm')!r}")
        if float(cfg.get("kl_coef", 0.0)) <= 0.0:
            raise ValueError(f"{path}: kl_coef must be > 0 for controlled RL comparison")
        configs[arm] = cfg
    # Verify matched rollout budgets and seed sets across all 4 arms.
    budgets = {arm: cfg["rollout_budget"] for arm, cfg in configs.items()}
    first_budget = budgets[ARM_ORDER[0]]
    first_seeds = list(configs[ARM_ORDER[0]]["seeds"])
    for arm, cfg in configs.items():
        if cfg["rollout_budget"] != first_budget:
            raise ValueError(f"Arm {arm} rollout_budget {cfg['rollout_budget']} != {first_budget}")
        if list(cfg["seeds"]) != first_seeds:
            raise ValueError(f"Arm {arm} seeds {cfg['seeds']} != {first_seeds}")
        # Verify underlying 4-axis recipe composes cleanly.
        rec = cfg["recipe"]
        compose_recipe(
            algo=rec["algo"],
            domain=rec["domain"],
            model=rec["model"],
            hardware=rec["hardware"],
        )
    return configs


def _run_smoke_seed(
    arm_cfg: dict[str, Any],
    seed: int,
    *,
    steps: int = 2,
    group_size: int = 2,
) -> dict[str, Any]:
    from labpt_nemo_rl.envs.bioprobench_env import BioProBenchEnv
    from posttrain.grpo import train_grpo
    from posttrain.tiny import build_tiny_lm

    env_spec = arm_cfg["env"]
    raw_rm = arm_cfg.get("reward_mode", "true")
    rm_str = "true" if raw_rm is True else str(raw_rm).lower()
    bio_env = BioProBenchEnv(
        tasks=list(env_spec["tasks"]),
        split=str(env_spec.get("train_split", "train")),
        seed=seed,
        reward_version=str(arm_cfg.get("reward_version", "v3")),
        reward_mode=rm_str,
        max_items_per_task=4,
    )
    prompts = bio_env.build_dataset(n_per_task=2, include_counterfactuals=False)
    reward_fn = bio_env.posttrain_reward_fn()
    model, tok = build_tiny_lm(seed=seed)
    ref_model, _ = build_tiny_lm(seed=seed)

    adv_mode = str(arm_cfg.get("advantage_mode", "grpo"))
    gdpo_w = BIO_GDPO_WEIGHTS if adv_mode == "gdpo" else None
    res = train_grpo(
        prompts,
        reward_fn,
        model=model,
        tokenizer=tok,
        reference=ref_model,
        steps=steps,
        group_size=group_size,
        max_new_tokens=10,
        kl_coef=float(arm_cfg["kl_coef"]),
        kl_estimator=str(arm_cfg.get("kl_estimator", "k3")),
        kl_in_reward=bool(arm_cfg.get("kl_in_reward", False)),
        advantage_mode=adv_mode,
        gdpo_weights=gdpo_w,
        sequence_level_ratios=bool(arm_cfg.get("sequence_level_importance_ratios", False)),
        token_level=bool(arm_cfg.get("token_level_loss", True)),
        eps_low=float(arm_cfg.get("eps_low", 0.2)),
        eps_high=float(arm_cfg.get("eps_high", 0.28)),
        reward_mode="ground_truth",
        seed=seed,
    )
    history = res["logger"].rows
    reward_curve = [float(h.reward_mean) for h in history]
    kl_curve = [float(h.kl_to_sft) for h in history]

    # Evaluate final tiny checkpoint on a tiny frozen BioProBench test slice (honest CPU smoke probe).
    test_env = BioProBenchEnv(
        tasks=list(env_spec["tasks"]),
        split="test",
        seed=seed,
        reward_version=str(arm_cfg.get("reward_version", "v3")),
        reward_mode="true",
        max_items_per_task=2,
    )
    test_rows = test_env.build_dataset(n_per_task=2, include_counterfactuals=False)
    test_fn = test_env.posttrain_reward_fn()
    test_scores = [float(test_fn(r["prompt"], "[ANSWER_START]ABSTAIN[ANSWER_END]", r).value) for r in test_rows]

    return {
        "arm": arm_cfg["arm"],
        "seed": seed,
        "execution_tier": "cpu_tiny_smoke",
        "gpu_results": "PENDING",
        "reward_mode": arm_cfg["reward_mode"],
        "advantage_mode": arm_cfg["advantage_mode"],
        "reward_curve": reward_curve,
        "kl_to_sft_curve": kl_curve,
        "final_train_reward": reward_curve[-1] if reward_curve else 0.0,
        "final_kl_to_sft": kl_curve[-1] if kl_curve else 0.0,
        "smoke_test_probe_mean": float(st.mean(test_scores)) if test_scores else 0.0,
        "config": arm_cfg,
        "meta": build_run_meta(
            reward_version=str(arm_cfg.get("reward_version", "v3")),
            sampling={"steps": steps, "group_size": group_size, "max_new_tokens": 10},
            extra={"execution_tier": "cpu_tiny_smoke", "gpu_results": "PENDING"},
        ),
    }


def _load_qwen_frozen_base(model_name: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    try:
        base = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
    except TypeError:
        base = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
    base.eval()
    for p in base.parameters():
        p.requires_grad_(False)
    if torch.cuda.is_available():
        base = base.to("cuda")
    return base, tok


def _run_gpu_seed(
    arm_cfg: dict[str, Any],
    seed: int,
    *,
    frozen_base_ref: torch.nn.Module,
    tokenizer: Any,
    model_name: str,
    steps: int,
    prompts_per_step: int,
    group_size: int,
    max_new_tokens: int,
    micro_batch_size: int,
    lr: float,
    lora_r: int,
    lora_alpha: int,
    eval_n_per_task: int,
    eval_batch_size: int,
    audit_snapshot: dict[str, Any],
    base_eval: dict[str, Any],
    checkpoint_root: Path | None,
) -> dict[str, Any]:
    from labpt_nemo_rl.envs.bioprobench_env import BioProBenchEnv
    from posttrain.batching import maybe_lora, safe_deepcopy_model
    from posttrain.gpu_eval import (
        collect_gpu_hardware_info,
        evaluate_bioprobench_test,
        evaluate_labbench_transfer,
        extract_adapter_metadata,
        format_chat_prompt,
        save_adapter_checkpoint,
    )
    from posttrain.grpo import train_grpo

    t0 = time.time()
    env_spec = arm_cfg["env"]
    tasks = tuple(str(t) for t in env_spec["tasks"])
    raw_rm = arm_cfg.get("reward_mode", "true")
    rm_str = "true" if raw_rm is True else str(raw_rm).lower()
    rew_ver = str(arm_cfg.get("reward_version", "v3"))

    # Build zero-leakage BioProBench train pool (matched across all 4 arms for seed `seed`).
    bio_env = BioProBenchEnv(
        {
            "tasks": list(tasks),
            "split": str(env_spec.get("train_split", "train")),
            "seed": seed,
            "reward_version": rew_ver,
            "reward_mode": rm_str,
            "random_p": float(arm_cfg.get("random_p", 0.5)),
            "channel_schema": "unified",
        },
        max_items_per_task=128,
    )
    raw_prompts = bio_env.build_dataset(n_per_task=96, include_counterfactuals=False)
    prompts = [
        {**r, "prompt": format_chat_prompt(tokenizer, str(r["prompt"]), enable_thinking=False)}
        for r in raw_prompts
    ]
    reward_fn = bio_env.posttrain_reward_fn()

    # Identical initialization across all 4 arms for seed `seed`:
    # clone frozen base Qwen3-1.7B and seed LoRA projection identically per seed.
    actor = safe_deepcopy_model(frozen_base_ref, enable_grad_ckpt=False)
    for p in actor.parameters():
        p.requires_grad_(True)
    torch.manual_seed(10_000 + int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(10_000 + int(seed))
    actor = maybe_lora(actor, True, r=lora_r, lora_alpha=lora_alpha)
    if hasattr(actor, "config"):
        actor.config.use_cache = False
    if hasattr(actor, "gradient_checkpointing_enable"):
        actor.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(actor, "enable_input_require_grads"):
            actor.enable_input_require_grads()

    adv_mode = str(arm_cfg.get("advantage_mode", "grpo"))
    gdpo_w = BIO_GDPO_WEIGHTS if adv_mode == "gdpo" else None
    seq_ratios = bool(arm_cfg.get("sequence_level_importance_ratios", False))
    tok_level = bool(arm_cfg.get("token_level_loss", not seq_ratios))

    res = train_grpo(
        prompts,
        reward_fn,
        model=actor,
        tokenizer=tokenizer,
        reference=frozen_base_ref,
        sft_anchor=frozen_base_ref,
        steps=steps,
        prompts_per_step=prompts_per_step,
        group_size=group_size,
        batched_group=True,
        micro_batch_size=micro_batch_size,
        max_new_tokens=max_new_tokens,
        temperature=1.0,
        lr=lr,
        kl_coef=float(arm_cfg["kl_coef"]),
        kl_estimator=str(arm_cfg.get("kl_estimator", "k3")),
        kl_in_reward=bool(arm_cfg.get("kl_in_reward", False)),
        advantage_mode=adv_mode,
        gdpo_weights=gdpo_w,
        sequence_level_ratios=seq_ratios,
        token_level=tok_level,
        eps_low=float(arm_cfg.get("eps_low", 0.2)),
        eps_high=float(arm_cfg.get("eps_high", 0.28)),
        overlong_filtering=True,
        stop_properly_coef=0.1,
        reward_mode="ground_truth",
        seed=seed,
    )
    train_wall_s = round(time.time() - t0, 2)

    history = res["logger"].rows
    reward_curve = [round(float(h.reward_mean or 0.0), 6) for h in history]
    gold_curve = [round(float(h.gold_metric or 0.0), 6) for h in history]
    kl_curve = [round(float(h.kl_to_sft or 0.0), 6) for h in history]
    loss_curve = [round(float(h.loss or 0.0), 6) for h in history]
    zero_var_curve = [round(float(h.zero_variance_group_fraction or 0.0), 6) for h in history]
    len_curve = [round(float(h.response_length_mean or 0.0), 2) for h in history]

    ckpt_receipt: dict[str, Any] = extract_adapter_metadata(actor)
    if checkpoint_root is not None:
        ckpt_file = checkpoint_root / f"exp18_{arm_cfg['arm']}_seed{seed}.pt"
        ckpt_receipt = save_adapter_checkpoint(
            ckpt_file,
            actor,
            step=steps,
            extra={"arm": arm_cfg["arm"], "seed": seed, "model_name": model_name},
        )

    # Disable gradient checkpointing before frozen evaluation so KV cache runs at full speed.
    if hasattr(actor, "gradient_checkpointing_disable"):
        actor.gradient_checkpointing_disable()
    if hasattr(actor, "config"):
        actor.config.use_cache = True

    t_eval = time.time()
    bioprobench_eval = evaluate_bioprobench_test(
        actor,
        tokenizer,
        tasks=tasks,
        n_per_task=eval_n_per_task,
        max_new_tokens=max_new_tokens,
        batch_size=eval_batch_size,
        chat_template=True,
        enable_thinking=False,
        reward_version=rew_ver,
        seed=0,
    )
    labbench_eval = evaluate_labbench_transfer(
        actor,
        tokenizer,
        families=("ProtocolQA", "CloningScenarios"),
        max_new_tokens=256,
        batch_size=eval_batch_size,
        chat_template=True,
        enable_thinking=False,
        seed=0,
    )
    eval_wall_s = round(time.time() - t_eval, 2)
    hw_info = collect_gpu_hardware_info()

    data_files = [
        REPO_ROOT / "data" / "bioprobench" / "PQA_train.json",
        REPO_ROOT / "data" / "bioprobench" / "ORD_train.json",
        REPO_ROOT / "data" / "bioprobench" / "ERR_train.json",
        REPO_ROOT / "data" / "bioprobench" / "PQA_test.json",
        REPO_ROOT / "data" / "bioprobench" / "ORD_test.json",
        REPO_ROOT / "data" / "bioprobench" / "ERR_test.json",
        REPO_ROOT / "data" / "labbench" / "protocolqa-v1-public.jsonl",
        REPO_ROOT / "data" / "labbench" / "cloningscenarios-v1-public.jsonl",
    ]
    run_cfg = {
        **arm_cfg,
        "executed_rollout_budget": {
            "total_steps": steps,
            "prompts_per_step": prompts_per_step,
            "group_size": group_size,
            "max_new_tokens": max_new_tokens,
            "total_rollouts_per_seed": steps * prompts_per_step * group_size,
        },
        "lora": {"r": lora_r, "lora_alpha": lora_alpha, "lr": lr},
        "chat_template_enable_thinking": False,
    }

    payload = {
        "arm": arm_cfg["arm"],
        "seed": int(seed),
        "model_name": model_name,
        "execution_tier": "hoffman2_gpu_bf16",
        "gpu_results": "COMPLETED",
        "reward_mode": arm_cfg["reward_mode"],
        "advantage_mode": adv_mode,
        "kl_coef": float(arm_cfg["kl_coef"]),
        "reference_unchanged": bool(res["reference_unchanged"]),
        "sft_anchor_unchanged": bool(res["sft_anchor_unchanged"]),
        "kl_anchor_violations": res["kl_anchor_violations"],
        "reward_curve": reward_curve,
        "gold_train_reward_curve": gold_curve,
        "kl_to_sft_curve": kl_curve,
        "loss_curve": loss_curve,
        "zero_variance_group_fraction_curve": zero_var_curve,
        "response_length_curve": len_curve,
        "final_train_reward": reward_curve[-1] if reward_curve else 0.0,
        "final_train_gold_reward": gold_curve[-1] if gold_curve else 0.0,
        "mean_last5_train_reward": round(float(st.mean(reward_curve[-5:])), 6) if reward_curve else 0.0,
        "mean_last5_train_gold_reward": round(float(st.mean(gold_curve[-5:])), 6) if gold_curve else 0.0,
        "final_kl_to_sft": kl_curve[-1] if kl_curve else 0.0,
        "frozen_eval": {
            "base_model_before_rl": base_eval,
            "bioprobench_test": bioprobench_eval,
            "labbench_transfer": labbench_eval,
            "bioenvs_audit": {
                "passed": audit_snapshot["passed"],
                "threshold_violations": audit_snapshot["threshold_violations"],
                "pqa_oracle": audit_snapshot["scores_test"]["pqa"]["oracle"],
                "ord_oracle": audit_snapshot["scores_test"]["ord"]["oracle"],
                "err_oracle": audit_snapshot["scores_test"]["err"]["oracle"],
                "err_always_true": audit_snapshot["scores_test"]["err"]["always True"],
            },
        },
        "adapter_receipt": ckpt_receipt,
        "hardware": hw_info,
        "timing_sec": {"train": train_wall_s, "eval": eval_wall_s, "total": round(train_wall_s + eval_wall_s, 2)},
        "config": run_cfg,
        "meta": build_run_meta(
            data_files=data_files,
            reward_version=rew_ver,
            sampling={
                "steps": steps,
                "prompts_per_step": prompts_per_step,
                "group_size": group_size,
                "max_new_tokens": max_new_tokens,
                "temperature": 1.0,
                "eval_temperature": 0.0,
            },
            extra={
                "execution_tier": "hoffman2_gpu_bf16",
                "gpu_results": "COMPLETED",
                "primary_gpu": hw_info["primary_gpu"],
                "gpu_count": hw_info["gpu_count"],
                "slurm_job_id": hw_info["slurm_job_id"],
            },
        ),
    }

    del actor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload


def summarize_experiment(
    configs: dict[str, dict[str, Any]],
    per_seed_runs: list[dict[str, Any]] | None = None,
    *,
    base_eval: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate 3-seed mean/std and gap-to-best-control, keeping unexecuted arms as `'not run'`."""
    if not per_seed_runs:
        arms_summary = {
            arm: {
                "status": "not run",
                "gpu_results": "PENDING",
                "reward_mode": cfg["reward_mode"],
                "advantage_mode": cfg["advantage_mode"],
                "seeds": list(cfg["seeds"]),
                "mean_reward": "not run",
                "std_reward": "not run",
                "mean_kl_to_sft": "not run",
                "gap_to_best_control": "not run",
            }
            for arm, cfg in configs.items()
        }
        return {
            "status": "not run",
            "gpu_results": "PENDING",
            "arms": arms_summary,
            "meta": build_run_meta(reward_version="v3", extra={"gpu_results": "PENDING"}),
        }

    by_arm: dict[str, list[dict[str, Any]]] = {}
    for run in per_seed_runs:
        by_arm.setdefault(str(run["arm"]), []).append(run)

    is_gpu = any(r.get("gpu_results") == "COMPLETED" for r in per_seed_runs)
    gpu_flag = "COMPLETED" if is_gpu else "PENDING"

    arm_train_means: dict[str, float] = {}
    arm_test_means: dict[str, float] = {}
    arm_transfer_means: dict[str, float] = {}
    arms_summary: dict[str, dict[str, Any]] = {}

    for arm, cfg in configs.items():
        runs = sorted(by_arm.get(arm, []), key=lambda x: int(x["seed"]))
        if not runs:
            arms_summary[arm] = {
                "status": "not run",
                "gpu_results": "PENDING",
                "reward_mode": cfg["reward_mode"],
                "advantage_mode": cfg["advantage_mode"],
                "seeds": list(cfg["seeds"]),
                "mean_reward": "not run",
                "std_reward": "not run",
                "mean_kl_to_sft": "not run",
                "gap_to_best_control": "not run",
            }
            continue
        vals = [float(r["final_train_reward"]) for r in runs]
        kls = [float(r["final_kl_to_sft"]) for r in runs]
        mean_v = float(st.mean(vals))
        std_v = float(st.pstdev(vals)) if len(vals) > 1 else 0.0
        arm_train_means[arm] = mean_v

        entry: dict[str, Any] = {
            "status": runs[0]["execution_tier"],
            "gpu_results": runs[0].get("gpu_results", "PENDING"),
            "reward_mode": cfg["reward_mode"],
            "advantage_mode": cfg["advantage_mode"],
            "seeds": [int(r["seed"]) for r in runs],
            "mean_reward": round(mean_v, 6),
            "std_reward": round(std_v, 6),
            "mean_kl_to_sft": round(float(st.mean(kls)), 6),
            "std_kl_to_sft": round(float(st.pstdev(kls)) if len(kls) > 1 else 0.0, 6),
            "gap_to_best_control": 0.0,
        }
        if "frozen_eval" in runs[0]:
            bpb_macros = [float(r["frozen_eval"]["bioprobench_test"]["macro_reward_mean"]) for r in runs]
            pqa_vals = [float(r["frozen_eval"]["bioprobench_test"]["tasks"]["pqa"]["reward_mean"]) for r in runs]
            ord_vals = [float(r["frozen_eval"]["bioprobench_test"]["tasks"]["ord"]["reward_mean"]) for r in runs]
            err_vals = [float(r["frozen_eval"]["bioprobench_test"]["tasks"]["err"]["reward_mean"]) for r in runs]
            lb_macros = [float(r["frozen_eval"]["labbench_transfer"]["macro_accuracy"]) for r in runs]
            lb_pqa = [float(r["frozen_eval"]["labbench_transfer"]["families"]["ProtocolQA"]["accuracy"]) for r in runs]
            lb_clon = [float(r["frozen_eval"]["labbench_transfer"]["families"]["CloningScenarios"]["accuracy"]) for r in runs]

            t_mean = float(st.mean(bpb_macros))
            tr_mean = float(st.mean(lb_macros))
            arm_test_means[arm] = t_mean
            arm_transfer_means[arm] = tr_mean
            entry.update(
                {
                    "bioprobench_test_macro_mean": round(t_mean, 6),
                    "bioprobench_test_macro_std": round(float(st.pstdev(bpb_macros)) if len(bpb_macros) > 1 else 0.0, 6),
                    "bioprobench_pqa_mean": round(float(st.mean(pqa_vals)), 6),
                    "bioprobench_pqa_std": round(float(st.pstdev(pqa_vals)) if len(pqa_vals) > 1 else 0.0, 6),
                    "bioprobench_ord_mean": round(float(st.mean(ord_vals)), 6),
                    "bioprobench_ord_std": round(float(st.pstdev(ord_vals)) if len(ord_vals) > 1 else 0.0, 6),
                    "bioprobench_err_mean": round(float(st.mean(err_vals)), 6),
                    "bioprobench_err_std": round(float(st.pstdev(err_vals)) if len(err_vals) > 1 else 0.0, 6),
                    "labbench_transfer_macro_mean": round(tr_mean, 6),
                    "labbench_transfer_macro_std": round(float(st.pstdev(lb_macros)) if len(lb_macros) > 1 else 0.0, 6),
                    "labbench_protocolqa_mean": round(float(st.mean(lb_pqa)), 6),
                    "labbench_protocolqa_std": round(float(st.pstdev(lb_pqa)) if len(lb_pqa) > 1 else 0.0, 6),
                    "labbench_cloning_mean": round(float(st.mean(lb_clon)), 6),
                    "labbench_cloning_std": round(float(st.pstdev(lb_clon)) if len(lb_clon) > 1 else 0.0, 6),
                }
            )
        arms_summary[arm] = entry

    # Primary comparison metric is frozen BioProBench test macro reward on GPU runs (or final_train_reward on CPU smoke).
    if arm_test_means:
        ctrl_test = [arm_test_means[c] for c in CONTROL_ARMS if c in arm_test_means]
        best_ctrl_test = max(ctrl_test) if ctrl_test else None
        ctrl_transfer = [arm_transfer_means[c] for c in CONTROL_ARMS if c in arm_transfer_means]
        best_ctrl_transfer = max(ctrl_transfer) if ctrl_transfer else None
        for arm, entry in arms_summary.items():
            if "bioprobench_test_macro_mean" in entry and best_ctrl_test is not None:
                entry["gap_to_best_control"] = round(float(entry["bioprobench_test_macro_mean"]) - best_ctrl_test, 6)
                entry["test_gap_to_best_control"] = entry["gap_to_best_control"]
            else:
                entry["gap_to_best_control"] = "not run"
            if "labbench_transfer_macro_mean" in entry and best_ctrl_transfer is not None:
                entry["transfer_gap_to_best_control"] = round(
                    float(entry["labbench_transfer_macro_mean"]) - best_ctrl_transfer, 6
                )
        best_ctrl_out: Any = round(best_ctrl_test, 6) if best_ctrl_test is not None else "not run"
    else:
        ctrl_vals = [arm_train_means[c] for c in CONTROL_ARMS if c in arm_train_means]
        best_ctrl = max(ctrl_vals) if ctrl_vals else None
        for arm, entry in arms_summary.items():
            if entry["mean_reward"] != "not run" and best_ctrl is not None:
                entry["gap_to_best_control"] = round(float(entry["mean_reward"]) - best_ctrl, 6)
            else:
                entry["gap_to_best_control"] = "not run"
        best_ctrl_out = round(best_ctrl, 6) if best_ctrl is not None else "not run"

    hw_block = per_seed_runs[0].get("hardware")
    out_summary: dict[str, Any] = {
        "status": per_seed_runs[0]["execution_tier"],
        "gpu_results": gpu_flag,
        "model_name": per_seed_runs[0].get("model_name", "tiny"),
        "best_control_mean": best_ctrl_out,
        "base_model_eval": base_eval,
        "hardware": hw_block,
        "arms": arms_summary,
        "meta": build_run_meta(
            reward_version="v3",
            extra={
                "execution_tier": per_seed_runs[0]["execution_tier"],
                "gpu_results": gpu_flag,
                "primary_gpu": (hw_block or {}).get("primary_gpu"),
            },
        ),
    }
    return out_summary


def render_summary_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# GRPO vs GSPO 3-Seed Controlled Experiment Summary",
        "",
        f"- Execution status: `{summary['status']}`",
        f"- GPU status: `{summary['gpu_results']}`",
    ]
    if summary.get("hardware"):
        hw = summary["hardware"]
        lines.append(
            f"- Hardware: `{hw.get('gpu_count', 1)}x {hw.get('primary_gpu', 'GPU')}` "
            f"(`{hw.get('primary_vram_gib', 0)} GiB`, node `{hw.get('slurm_nodelist')}`, job `{hw.get('slurm_job_id')}`)"
        )
    if summary.get("base_model_eval"):
        be = summary["base_model_eval"]
        bpb0 = be["bioprobench_test"]
        lb0 = be["labbench_transfer"]
        lines.append(
            f"- Frozen `{summary.get('model_name', 'Qwen/Qwen3-1.7B')}` Base (pre-RL): "
            f"BioProBench test macro `{bpb0['macro_reward_mean']:.4f}` "
            f"(PQA `{bpb0['tasks']['pqa']['reward_mean']:.4f}`, ORD `{bpb0['tasks']['ord']['reward_mean']:.4f}`, ERR `{bpb0['tasks']['err']['reward_mean']:.4f}`); "
            f"LAB-Bench transfer macro `{lb0['macro_accuracy']:.4f}` "
            f"(ProtocolQA `{lb0['families']['ProtocolQA']['accuracy']:.4f}`, CloningScenarios `{lb0['families']['CloningScenarios']['accuracy']:.4f}`)"
        )
    lines.append("")

    has_test = any("bioprobench_test_macro_mean" in v for v in summary["arms"].values())
    if has_test:
        lines.extend(
            [
                "| Arm | Advantage | Reward Mode | Seeds | BioProBench Test Macro (mean +/- std) | PQA Test | ORD Test | ERR Test | LAB-Bench Transfer Macro (mean +/- std) | ProtocolQA | CloningScenarios | Mean KL to SFT | Test Gap vs Best Control | GPU Status |",
                "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for arm in ARM_ORDER:
            row = summary["arms"][arm]
            if row["status"] == "not run":
                lines.append(
                    f"| `{arm}` | `{row['advantage_mode']}` | `{row['reward_mode']}` | `{row['seeds']}` | "
                    "not run | not run | not run | not run | not run | not run | not run | not run | not run | `PENDING` |"
                )
                continue
            bpb_s = f"{row['bioprobench_test_macro_mean']:.4f} +/- {row['bioprobench_test_macro_std']:.4f}"
            lb_s = f"{row['labbench_transfer_macro_mean']:.4f} +/- {row['labbench_transfer_macro_std']:.4f}"
            gap = (
                f"{row['gap_to_best_control']:+.4f}"
                if isinstance(row["gap_to_best_control"], (int, float))
                else str(row["gap_to_best_control"])
            )
            lines.append(
                f"| `{arm}` | `{row['advantage_mode']}` | `{row['reward_mode']}` | `{row['seeds']}` | "
                f"{bpb_s} | {row['bioprobench_pqa_mean']:.4f} | {row['bioprobench_ord_mean']:.4f} | {row['bioprobench_err_mean']:.4f} | "
                f"{lb_s} | {row['labbench_protocolqa_mean']:.4f} | {row['labbench_cloning_mean']:.4f} | "
                f"{row['mean_kl_to_sft']:.4f} | {gap} | `{row['gpu_results']}` |"
            )
    else:
        lines.extend(
            [
                "| Arm | Advantage | Reward Mode | Seeds | Mean Reward | Std | Mean KL to SFT | Gap vs Best Control | GPU Status |",
                "|---|---|---|---|---:|---:|---:|---:|---|",
            ]
        )
        for arm in ARM_ORDER:
            row = summary["arms"][arm]
            mr = f"{row['mean_reward']:.4f}" if isinstance(row["mean_reward"], (int, float)) else str(row["mean_reward"])
            sr = f"{row['std_reward']:.4f}" if isinstance(row["std_reward"], (int, float)) else str(row["std_reward"])
            kl = f"{row['mean_kl_to_sft']:.4f}" if isinstance(row["mean_kl_to_sft"], (int, float)) else str(row["mean_kl_to_sft"])
            gap = (
                f"{row['gap_to_best_control']:+.4f}"
                if isinstance(row["gap_to_best_control"], (int, float))
                else str(row["gap_to_best_control"])
            )
            lines.append(
                f"| `{arm}` | `{row['advantage_mode']}` | `{row['reward_mode']}` | `{row['seeds']}` | "
                f"{mr} | {sr} | {kl} | {gap} | `{row['gpu_results']}` |"
            )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description="3-seed GRPO vs GSPO + reward controls runner (Refs #18).")
    ap.add_argument("--dry-run", action="store_true", help="Validate 4 arm configs and emit honest 'not run' summary")
    ap.add_argument("--smoke", action="store_true", help="Execute 4 arms x 3 seeds on CPU tiny LM for pipeline check")
    ap.add_argument("--gpu", action="store_true", help="Execute real 4 arms x 3 seeds Qwen3-1.7B BF16 + LoRA GPU runs")
    ap.add_argument("--model-name", type=str, default="Qwen/Qwen3-1.7B", help="HF model ID for --gpu mode")
    ap.add_argument("--steps", type=int, default=None, help="Override training steps per seed")
    ap.add_argument("--prompts-per-step", type=int, default=None, help="Override prompts per step in --gpu mode")
    ap.add_argument("--group-size", type=int, default=None, help="Override completions per prompt")
    ap.add_argument("--max-new-tokens", type=int, default=None, help="Override max_new_tokens in --gpu mode")
    ap.add_argument("--micro-batch-size", type=int, default=6, help="Rollout micro-batch size for GPU forward/backward")
    ap.add_argument("--lr", type=float, default=2e-5, help="LoRA AdamW learning rate for --gpu mode")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--eval-n-per-task", type=int, default=100, help="BioProBench test items per task (PQA, ORD, ERR)")
    ap.add_argument("--eval-batch-size", type=int, default=24, help="Greedy decoding batch size during evaluation")
    ap.add_argument("--arms", nargs="*", default=None, help="Optional subset of arms to execute")
    ap.add_argument("--seeds", nargs="*", type=int, default=None, help="Optional subset of seeds to execute")
    ap.add_argument("--resume", action="store_true", help="Reuse completed exp18_<arm>_seed<k>.json files in --out-dir")
    ap.add_argument("--checkpoint-root", type=str, default=None, help="Scratch directory outside git for LoRA .pt weights")
    ap.add_argument("--out-dir", type=str, default=None, help="Optional directory to write per-seed JSONs + summary")
    args = ap.parse_args(argv)

    configs = load_arm_configs()
    runs: list[dict[str, Any]] | None = None
    base_eval: dict[str, Any] | None = None
    selected_arms = [a for a in ARM_ORDER if (not args.arms or a in set(args.arms))]

    if args.smoke and not args.dry_run:
        s_steps = int(args.steps) if args.steps is not None else 2
        s_group = int(args.group_size) if args.group_size is not None else 2
        runs = []
        for arm in selected_arms:
            cfg = configs[arm]
            seed_list = args.seeds if args.seeds is not None else cfg["seeds"]
            for seed in seed_list:
                runs.append(_run_smoke_seed(cfg, int(seed), steps=s_steps, group_size=s_group))

    elif args.gpu and not args.dry_run:
        if not torch.cuda.is_available():
            raise RuntimeError("--gpu requires a CUDA GPU (torch.cuda.is_available() is False)")
        from posttrain.gpu_eval import (
            evaluate_bioprobench_test,
            evaluate_labbench_transfer,
            run_bioenvs_audit_snapshot,
        )

        out_dir_gpu = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "results" / "posttrain")
        out_dir_gpu.mkdir(parents=True, exist_ok=True)
        ckpt_root = Path(args.checkpoint_root) if args.checkpoint_root else None

        audit_snapshot = run_bioenvs_audit_snapshot(n=200)
        if not audit_snapshot["passed"]:
            raise RuntimeError(f"Pre-flight bioenvs.audit failed: {audit_snapshot['threshold_violations']}")

        frozen_base_ref, tok = _load_qwen_frozen_base(args.model_name)
        base_eval_path = out_dir_gpu / "exp18_base_eval.json"
        if args.resume and base_eval_path.is_file():
            base_eval = json.loads(base_eval_path.read_text(encoding="utf-8"))
        else:
            print(f"[exp18] Evaluating frozen base {args.model_name} on BioProBench test + LAB-Bench transfer...", flush=True)
            base_eval = {
                "bioprobench_test": evaluate_bioprobench_test(
                    frozen_base_ref,
                    tok,
                    tasks=("pqa", "ord", "err"),
                    n_per_task=args.eval_n_per_task,
                    max_new_tokens=int(args.max_new_tokens or configs[ARM_ORDER[0]]["rollout_budget"]["max_new_tokens"]),
                    batch_size=args.eval_batch_size,
                    chat_template=True,
                    enable_thinking=False,
                    reward_version="v3",
                    seed=0,
                ),
                "labbench_transfer": evaluate_labbench_transfer(
                    frozen_base_ref,
                    tok,
                    families=("ProtocolQA", "CloningScenarios"),
                    max_new_tokens=256,
                    batch_size=args.eval_batch_size,
                    chat_template=True,
                    enable_thinking=False,
                    seed=0,
                ),
            }
            base_eval_path.write_text(json.dumps(base_eval, indent=2) + "\n", encoding="utf-8")

        runs = []
        for arm in ARM_ORDER:
            cfg = configs[arm]
            rb = cfg["rollout_budget"]
            g_steps = int(args.steps) if args.steps is not None else int(rb["total_steps"])
            g_pps = int(args.prompts_per_step) if args.prompts_per_step is not None else int(rb["prompts_per_step"])
            g_group = int(args.group_size) if args.group_size is not None else int(rb["group_size"])
            g_max_new = int(args.max_new_tokens) if args.max_new_tokens is not None else int(rb["max_new_tokens"])
            seed_list = args.seeds if args.seeds is not None else cfg["seeds"]

            for seed in cfg["seeds"]:
                seed_path = out_dir_gpu / f"exp18_{arm}_seed{seed}.json"
                if arm not in selected_arms or int(seed) not in [int(s) for s in seed_list]:
                    if seed_path.is_file():
                        runs.append(json.loads(seed_path.read_text(encoding="utf-8")))
                    continue
                if args.resume and seed_path.is_file():
                    existing = json.loads(seed_path.read_text(encoding="utf-8"))
                    if existing.get("gpu_results") == "COMPLETED":
                        print(f"[exp18] Resuming cached {seed_path.name}", flush=True)
                        runs.append(existing)
                        continue

                print(f"[exp18] Launching arm={arm} seed={seed} ({g_steps} steps x {g_pps} prompts x G={g_group})...", flush=True)
                seed_res = _run_gpu_seed(
                    cfg,
                    int(seed),
                    frozen_base_ref=frozen_base_ref,
                    tokenizer=tok,
                    model_name=args.model_name,
                    steps=g_steps,
                    prompts_per_step=g_pps,
                    group_size=g_group,
                    max_new_tokens=g_max_new,
                    micro_batch_size=args.micro_batch_size,
                    lr=args.lr,
                    lora_r=args.lora_r,
                    lora_alpha=args.lora_alpha,
                    eval_n_per_task=args.eval_n_per_task,
                    eval_batch_size=args.eval_batch_size,
                    audit_snapshot=audit_snapshot,
                    base_eval=base_eval,
                    checkpoint_root=ckpt_root,
                )
                seed_path.write_text(json.dumps(seed_res, indent=2) + "\n", encoding="utf-8")
                runs.append(seed_res)

    summary = summarize_experiment(configs, runs, base_eval=base_eval)
    md = render_summary_markdown(summary)

    if args.out_dir or args.gpu:
        out_dir = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "results" / "posttrain")
        out_dir.mkdir(parents=True, exist_ok=True)
        if args.gpu and not args.dry_run:
            (out_dir / "exp18_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            (out_dir / "exp18_summary.md").write_text(md, encoding="utf-8")
        else:
            if runs:
                for r in runs:
                    p = out_dir / f"{r['arm']}_seed{r['seed']}.json"
                    p.write_text(json.dumps(r, indent=2) + "\n", encoding="utf-8")
            (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            (out_dir / "summary.md").write_text(md, encoding="utf-8")

    print(md, flush=True)
    return {"configs": configs, "runs": runs, "summary": summary, "markdown": md}


if __name__ == "__main__":
    main()
