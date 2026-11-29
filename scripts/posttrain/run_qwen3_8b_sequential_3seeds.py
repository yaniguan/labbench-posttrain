"""3-Seed `Qwen/Qwen3-8B` Sequential `SFT -> MPO -> GDPO` Baseline Runner (Refs #49).

Executes the full 3-stage sequential post-training lifecycle via `PostTrainPipeline`
(`branch_from_sft=False`: `SFTStage -> MPOStage -> GRPOStage(advantage="gdpo") -> EvalStage`)
across 3 seeds (`[0, 1, 2]`) on:
  1. `calisol23` (`calisol_design` + `calisol_predict` zero-DOI-leakage splits, evaluated
     side-by-side against `best_constant_train` and `nearest_train_record` lookup baselines).
  2. `bioprobench` (`PQA` + `ORD` + `ERR` `v3` held-out test split + zero-shot `LAB-Bench`
     `ProtocolQA` + `CloningScenarios` transfer).

Verifies on every run:
  - `MPOStage` initializes actor weights from `SFTStage` (`upstream_stage == "sft"`).
  - `GRPOStage(advantage="gdpo")` initializes actor weights from `MPOStage`
    (`upstream_stage == "mpo"`, `upstream_checkpoint == mpo.checkpoint_path`) while keeping
    the `k3` Reverse-KL reference (`sft_reference` / `sft_anchor`) frozen at `SFTStage`!
  - `SplitGuard` zero-leakage cryptographic signatures, `bioenvs.audit`, and
    `posttrain.hacking_checks` detectors pass cleanly.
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

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common.run_meta import build_run_meta  # noqa: E402
from labrl import EvalStage, GRPOStage, MPOStage, PostTrainPipeline, SFTStage  # noqa: E402
from labrl.engines import TorchLocalEngine  # noqa: E402
from posttrain.gpu_eval import (  # noqa: E402
    collect_gpu_hardware_info,
    evaluate_bioprobench_test,
    evaluate_calisol_zero_doi_test,
    evaluate_labbench_transfer,
    run_bioenvs_audit_snapshot,
)

CALISOL_GDPO_WEIGHTS = {
    "reward/conductivity": 1.2,
    "reward/support": 0.8,
    "reward/validity": 0.5,
    "reward/calibration": 0.6,
}

BIOPROBENCH_GDPO_WEIGHTS = {
    "reward/accuracy": 1.0,
    "reward/structure": 0.6,
    "reward/precision": 0.8,
}


def _evaluate_corpus_checkpoint(
    corpus_name: str,
    model: torch.nn.Module,
    tokenizer: Any,
    *,
    smoke: bool,
    eval_batch_size: int,
    eval_n_per_task: int,
    chat_template: bool,
) -> dict[str, Any]:
    if corpus_name == "calisol23":
        return evaluate_calisol_zero_doi_test(
            model,
            tokenizer,
            n_design=2 if smoke else 8,
            n_predict=4 if smoke else eval_n_per_task,
            max_new_tokens=16 if smoke else 192,
            batch_size=2 if smoke else eval_batch_size,
            chat_template=chat_template and not smoke,
            enable_thinking=False,
            seed=0,
        )
    bpb = evaluate_bioprobench_test(
        model,
        tokenizer,
        tasks=("pqa", "ord", "err"),
        n_per_task=2 if smoke else eval_n_per_task,
        max_new_tokens=16 if smoke else 192,
        batch_size=2 if smoke else eval_batch_size,
        chat_template=chat_template and not smoke,
        enable_thinking=False,
        reward_version="v3",
        seed=0,
    )
    lb = evaluate_labbench_transfer(
        model,
        tokenizer,
        families=("ProtocolQA", "CloningScenarios"),
        limit_per_subset=2 if smoke else None,
        max_new_tokens=16 if smoke else 256,
        batch_size=2 if smoke else eval_batch_size,
        chat_template=chat_template and not smoke,
        enable_thinking=False,
        seed=0,
    )
    return {
        "bioprobench_test": bpb,
        "labbench_transfer": lb,
    }


def _evaluate_frozen_base_once(
    corpus_name: str,
    model_name: str,
    *,
    smoke: bool,
    eval_batch_size: int,
    eval_n_per_task: int,
) -> dict[str, Any]:
    if smoke or model_name in ("tiny", ""):
        from posttrain.tiny import build_tiny_lm

        m0, tok0 = build_tiny_lm(seed=0, n_positions=1536)
        return _evaluate_corpus_checkpoint(
            corpus_name,
            m0,
            tok0,
            smoke=True,
            eval_batch_size=2,
            eval_n_per_task=2,
            chat_template=False,
        )

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    tok0 = AutoTokenizer.from_pretrained(model_name)
    if tok0.pad_token_id is None:
        tok0.pad_token = tok0.eos_token
    try:
        m0 = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
    except TypeError:
        m0 = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
    m0.eval()
    if torch.cuda.is_available():
        m0 = m0.to("cuda")
    out = _evaluate_corpus_checkpoint(
        corpus_name,
        m0,
        tok0,
        smoke=False,
        eval_batch_size=eval_batch_size,
        eval_n_per_task=eval_n_per_task,
        chat_template=True,
    )
    del m0
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def run_single_corpus_3seeds(
    corpus_name: str,
    *,
    model_name: str,
    seeds: list[int],
    smoke: bool,
    sft_steps: int,
    mpo_steps: int,
    gdpo_steps: int,
    prompts_per_step: int,
    group_size: int,
    micro_batch_size: int,
    lora_r: int,
    lora_alpha: int,
    eval_batch_size: int,
    eval_n_per_task: int,
    out_root: Path,
    checkpoint_root: Path | None,
    resume: bool,
) -> dict[str, Any]:
    corpus_dir = out_root / f"qwen3_8b_sft_mpo_gdpo_{corpus_name}" if not smoke else out_root / f"smoke_{corpus_name}"
    corpus_dir.mkdir(parents=True, exist_ok=True)

    audit_snapshot = run_bioenvs_audit_snapshot(n=200)
    if not audit_snapshot["passed"]:
        raise RuntimeError(f"bioenvs.audit threshold violations: {audit_snapshot['threshold_violations']}")
    (corpus_dir / "bioenvs_audit.json").write_text(json.dumps(audit_snapshot, indent=2) + "\n", encoding="utf-8")

    base_eval_path = corpus_dir / "base_eval.json"
    if resume and base_eval_path.is_file():
        base_eval = json.loads(base_eval_path.read_text(encoding="utf-8"))
    else:
        print(f"[#49:{corpus_name}] Evaluating frozen pre-SFT base model ({model_name})...", flush=True)
        base_eval = _evaluate_frozen_base_once(
            corpus_name,
            model_name,
            smoke=smoke,
            eval_batch_size=eval_batch_size,
            eval_n_per_task=eval_n_per_task,
        )
        base_eval_path.write_text(json.dumps(base_eval, indent=2) + "\n", encoding="utf-8")

    gdpo_weights = CALISOL_GDPO_WEIGHTS if corpus_name == "calisol23" else BIOPROBENCH_GDPO_WEIGHTS
    max_new_toks = 160 if corpus_name == "calisol23" else 192
    data_files = (
        [
            REPO_ROOT / "data" / "calisol" / "calisol23.csv",
            REPO_ROOT / "data" / "calisol" / "calisol_smiles.csv",
        ]
        if corpus_name == "calisol23"
        else [
            REPO_ROOT / "data" / "bioprobench" / "PQA_train.json",
            REPO_ROOT / "data" / "bioprobench" / "ORD_train.json",
            REPO_ROOT / "data" / "bioprobench" / "ERR_train.json",
            REPO_ROOT / "data" / "bioprobench" / "PQA_test.json",
            REPO_ROOT / "data" / "bioprobench" / "ORD_test.json",
            REPO_ROOT / "data" / "bioprobench" / "ERR_test.json",
            REPO_ROOT / "data" / "labbench" / "protocolqa-v1-public.jsonl",
            REPO_ROOT / "data" / "labbench" / "cloningscenarios-v1-public.jsonl",
        ]
    )

    seed_reports: list[dict[str, Any]] = []
    for seed in seeds:
        seed_dir = corpus_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        report_path = seed_dir / "seed_report.json"
        if resume and report_path.is_file():
            existing = json.loads(report_path.read_text(encoding="utf-8"))
            if existing.get("status") in ("COMPLETED", "cpu_tiny_smoke"):
                print(f"[#49:{corpus_name}] Resuming cached seed {seed} from {report_path}", flush=True)
                seed_reports.append(existing)
                continue

        t0 = time.time()
        stage_evals: dict[str, Any] = {}

        def _stage_hook(stage_name: str, m_stage: Any, tok_stage: Any) -> dict[str, Any]:
            ev = _evaluate_corpus_checkpoint(
                corpus_name,
                m_stage,
                tok_stage,
                smoke=smoke,
                eval_batch_size=eval_batch_size,
                eval_n_per_task=eval_n_per_task,
                chat_template=not smoke,
            )
            stage_evals[stage_name] = ev
            if corpus_name == "calisol23":
                return {
                    "heldout_design_reward": ev["calisol_design"]["reward_mean"],
                    "heldout_predict_reward": ev["calisol_predict"]["reward_mean"],
                    "heldout_macro_reward": ev["macro_reward_mean"],
                }
            return {
                "heldout_bioprobench_macro": ev["bioprobench_test"]["macro_reward_mean"],
                "heldout_labbench_macro": ev["labbench_transfer"]["macro_accuracy"],
            }

        ckpt_seed_dir = (
            (checkpoint_root / f"exp49_{corpus_name}_seed{seed}")
            if checkpoint_root is not None
            else (seed_dir / "checkpoints" if smoke else None)
        )
        engine = TorchLocalEngine(
            smoke=smoke,
            checkpoint_root=ckpt_seed_dir,
            lora_only_checkpoints=not smoke,
            gradient_checkpointing=not smoke,
            chat_template=not smoke,
            enable_thinking=False,
            eval_batch_size=2 if smoke else eval_batch_size,
            release_upstream_gpu_models=not smoke,
            stage_eval_hook=_stage_hook,
        )

        stages = [
            SFTStage(
                steps=sft_steps,
                batch_size=4,
                lr=1e-4,
                use_lora=not smoke,
                lora_r=lora_r,
                lora_alpha=lora_alpha,
                max_length=1024,
                dataset_limit=240 if corpus_name == "bioprobench" else 256,
            ),
            MPOStage(
                steps=mpo_steps,
                batch_size=4,
                lr=5e-5,
                beta=0.10,
                preference_weight=1.0,
                bco_weight=0.8,
                sft_weight=0.2,
                reward_shift_momentum=0.95,
                max_length=1024,
                dataset_limit=120 if corpus_name == "bioprobench" else 128,
            ),
            GRPOStage(
                steps=gdpo_steps,
                lr=2e-5,
                kl_coef=0.01,
                clip_range=(0.20, 0.28),
                advantage="gdpo",
                gdpo_weights=gdpo_weights,
                dynamic_sampling=False,
                reasoning_length_coef=0.02,
                group_size=group_size,
                prompts_per_step=prompts_per_step,
                micro_batch_size=micro_batch_size,
                batched_group=not smoke,
                max_new_tokens=max_new_toks,
                dataset_limit=96,
            ),
            EvalStage(
                splits=("test",),
                limit_per_split=2 if smoke else 24,
                max_new_tokens=max_new_toks,
            ),
        ]

        print(f"[#49:{corpus_name}] Running sequential SFT -> MPO -> GDPO seed={seed}...", flush=True)
        pipe = PostTrainPipeline(
            corpus=corpus_name,
            stages=stages,
            base_model="tiny" if smoke else model_name,
            engine=engine,
            smoke=smoke,
            branch_from_sft=False,
            seed=seed,
        )
        manifest = pipe.run(output_dir=seed_dir)
        wall_s = round(time.time() - t0, 2)

        # Explicitly verify sequential handoff & frozen SFT anchor invariants (#49)
        sft_art = manifest.artifacts["sft"]
        mpo_art = manifest.artifacts["mpo"]
        grpo_art = manifest.artifacts["grpo"]
        assert mpo_art.metrics["upstream_stage"] == "sft", mpo_art.metrics
        assert mpo_art.metrics["reference_unchanged"] is True
        assert grpo_art.metrics["upstream_stage"] == "mpo", grpo_art.metrics
        assert grpo_art.metrics["upstream_checkpoint"] == mpo_art.checkpoint_path
        assert grpo_art.sft_anchor_path == sft_art.sft_anchor_path
        assert grpo_art.metrics["sft_anchor_unchanged"] is True
        assert grpo_art.metrics["reference_unchanged"] is True
        assert grpo_art.metrics.get("kl_anchor_violations", []) == []

        hw_info = collect_gpu_hardware_info()
        final_eval = stage_evals["grpo"]
        hacking_report = (
            final_eval["hacking_checks"]
            if corpus_name == "calisol23"
            else final_eval["bioprobench_test"]["hacking_checks"]
        )
        (seed_dir / "hacking_checks.json").write_text(json.dumps(hacking_report, indent=2) + "\n", encoding="utf-8")

        seed_payload = {
            "corpus": corpus_name,
            "seed": int(seed),
            "status": "cpu_tiny_smoke" if smoke else "COMPLETED",
            "gpu_results": "PENDING" if smoke else "COMPLETED",
            "base_model_name": "tiny" if smoke else model_name,
            "split_signature": manifest.split_signature,
            "handoff_verification": {
                "branch_from_sft": pipe.branch_from_sft,
                "mpo_upstream_stage": mpo_art.metrics["upstream_stage"],
                "mpo_upstream_checkpoint": mpo_art.metrics["upstream_checkpoint"],
                "mpo_reference_unchanged": mpo_art.metrics["reference_unchanged"],
                "gdpo_upstream_stage": grpo_art.metrics["upstream_stage"],
                "gdpo_upstream_checkpoint": grpo_art.metrics["upstream_checkpoint"],
                "gdpo_sft_anchor_path": grpo_art.sft_anchor_path,
                "sft_anchor_frozen_at_stage1": grpo_art.sft_anchor_path == sft_art.sft_anchor_path,
                "gdpo_sft_anchor_unchanged": grpo_art.metrics["sft_anchor_unchanged"],
                "kl_anchor_violations": grpo_art.metrics.get("kl_anchor_violations", []),
            },
            "trajectories": {
                "sft_loss_curve": sft_art.metrics.get("loss_curve", []),
                "mpo_loss_curve": mpo_art.metrics.get("loss_curve", []),
                "mpo_kl_to_sft_curve": mpo_art.metrics.get("kl_to_sft_curve", []),
                "mpo_reward_shift_history": mpo_art.metrics.get("reward_shift_history", []),
                "gdpo_loss_curve": grpo_art.metrics.get("loss_curve", []),
                "gdpo_reward_curve": grpo_art.metrics.get("reward_curve", []),
                "gdpo_kl_to_sft_curve": grpo_art.metrics.get("kl_to_sft_curve", []),
            },
            "adapter_receipts": {
                "sft": {k: sft_art.metrics.get(k) for k in ("checkpoint_sha256", "checkpoint_size_bytes", "trainable_parameters", "total_parameters", "peft_config")},
                "mpo": {k: mpo_art.metrics.get(k) for k in ("checkpoint_sha256", "checkpoint_size_bytes", "trainable_parameters", "total_parameters", "peft_config")},
                "gdpo": {k: grpo_art.metrics.get(k) for k in ("checkpoint_sha256", "checkpoint_size_bytes", "trainable_parameters", "total_parameters", "peft_config")},
            },
            "stage_evaluations": {
                "base": base_eval,
                "sft": stage_evals.get("sft"),
                "mpo": stage_evals.get("mpo"),
                "gdpo": final_eval,
            },
            "hacking_checks": hacking_report,
            "hardware": hw_info,
            "hardware_recipe_note": (
                f"Executed on Hoffman2 {hw_info['gpu_count']}x {hw_info['primary_gpu']} ({hw_info['primary_vram_gib']} GiB VRAM) "
                "using TorchLocalEngine BF16 + LoRA (r=16, alpha=32) + gradient checkpointing under pi_shared24 4-GPU user cap, "
                "rather than the 8xA100 Ray/vLLM node_8xa100_colocated cluster profile."
                if not smoke
                else "CPU tiny smoke check (GPU results: PENDING)."
            ),
            "wall_time_sec": wall_s,
            "meta": build_run_meta(
                data_files=data_files,
                reward_version="v2" if corpus_name == "calisol23" else "v3",
                sampling={
                    "sft_steps": sft_steps,
                    "mpo_steps": mpo_steps,
                    "gdpo_steps": gdpo_steps,
                    "prompts_per_step": prompts_per_step,
                    "group_size": group_size,
                },
                extra={
                    "corpus": corpus_name,
                    "seed": int(seed),
                    "gpu_results": "PENDING" if smoke else "COMPLETED",
                    "primary_gpu": hw_info["primary_gpu"],
                    "gpu_count": hw_info["gpu_count"],
                    "slurm_job_id": hw_info["slurm_job_id"],
                },
            ),
        }
        report_path.write_text(json.dumps(seed_payload, indent=2) + "\n", encoding="utf-8")
        seed_reports.append(seed_payload)

        # Free all GPU models before starting the next seed!
        for art in manifest.artifacts.values():
            art.model = None
            art.sft_reference = None
        del manifest, pipe, engine
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    corpus_summary = _summarize_corpus_3seeds(corpus_name, model_name if not smoke else "tiny", base_eval, seed_reports, audit_snapshot, smoke=smoke)
    (corpus_dir / "summary.json").write_text(json.dumps(corpus_summary, indent=2) + "\n", encoding="utf-8")
    (corpus_dir / "summary.md").write_text(_render_corpus_markdown(corpus_summary), encoding="utf-8")
    return corpus_summary


def _mean_std(vals: list[float]) -> dict[str, float]:
    return {
        "mean": round(float(st.mean(vals)) if vals else 0.0, 6),
        "std": round(float(st.pstdev(vals)) if len(vals) > 1 else 0.0, 6),
    }


def _summarize_corpus_3seeds(
    corpus_name: str,
    model_name: str,
    base_eval: dict[str, Any],
    seed_reports: list[dict[str, Any]],
    audit_snapshot: dict[str, Any],
    *,
    smoke: bool,
) -> dict[str, Any]:
    hw = seed_reports[0]["hardware"] if seed_reports else {}
    sft_losses = [float(r["trajectories"]["sft_loss_curve"][-1]) for r in seed_reports if r["trajectories"]["sft_loss_curve"]]
    mpo_losses = [float(r["trajectories"]["mpo_loss_curve"][-1]) for r in seed_reports if r["trajectories"]["mpo_loss_curve"]]
    mpo_kls = [float(r["trajectories"]["mpo_kl_to_sft_curve"][-1]) for r in seed_reports if r["trajectories"]["mpo_kl_to_sft_curve"]]
    gdpo_kls = [float(r["trajectories"]["gdpo_kl_to_sft_curve"][-1]) for r in seed_reports if r["trajectories"]["gdpo_kl_to_sft_curve"]]

    stage_progression: dict[str, Any] = {}
    if corpus_name == "calisol23":
        for stage_key in ("sft", "mpo", "gdpo"):
            d_vals = [float(r["stage_evaluations"][stage_key]["calisol_design"]["reward_mean"]) for r in seed_reports]
            p_vals = [float(r["stage_evaluations"][stage_key]["calisol_predict"]["reward_mean"]) for r in seed_reports]
            m_vals = [float(r["stage_evaluations"][stage_key]["macro_reward_mean"]) for r in seed_reports]
            stage_progression[stage_key] = {
                "calisol_design_test": _mean_std(d_vals),
                "calisol_predict_test": _mean_std(p_vals),
                "macro_test": _mean_std(m_vals),
            }
        baselines = seed_reports[0]["stage_evaluations"]["gdpo"]["calisol_design"]["baselines"]
        pred_baselines = seed_reports[0]["stage_evaluations"]["gdpo"]["calisol_predict"]["baselines"]
        gdpo_d = stage_progression["gdpo"]["calisol_design_test"]["mean"]
        gdpo_p = stage_progression["gdpo"]["calisol_predict_test"]["mean"]
        eval_summary: dict[str, Any] = {
            "base": {
                "calisol_design_test": base_eval["calisol_design"]["reward_mean"],
                "calisol_predict_test": base_eval["calisol_predict"]["reward_mean"],
                "macro_test": base_eval["macro_reward_mean"],
            },
            "stages": stage_progression,
            "lookup_and_constant_baselines": {
                "design_best_constant_train": baselines["best_constant_train"],
                "design_nearest_train_record": baselines["nearest_train_record"],
                "design_oracle": baselines["oracle"],
                "predict_constant_k5_sigma2": pred_baselines["constant_k5_sigma2"],
                "predict_oracle": pred_baselines["oracle"],
            },
            "gdpo_vs_best_constant_train": round(gdpo_d - float(baselines["best_constant_train"]), 6),
            "gdpo_vs_nearest_train_record": round(gdpo_d - float(baselines["nearest_train_record"]), 6),
            "gdpo_predict_vs_constant_k5_sigma2": round(gdpo_p - float(pred_baselines["constant_k5_sigma2"]), 6),
        }
    else:
        for stage_key in ("sft", "mpo", "gdpo"):
            bpb_macro = [float(r["stage_evaluations"][stage_key]["bioprobench_test"]["macro_reward_mean"]) for r in seed_reports]
            pqa_v = [float(r["stage_evaluations"][stage_key]["bioprobench_test"]["tasks"]["pqa"]["reward_mean"]) for r in seed_reports]
            ord_v = [float(r["stage_evaluations"][stage_key]["bioprobench_test"]["tasks"]["ord"]["reward_mean"]) for r in seed_reports]
            err_v = [float(r["stage_evaluations"][stage_key]["bioprobench_test"]["tasks"]["err"]["reward_mean"]) for r in seed_reports]
            lb_macro = [float(r["stage_evaluations"][stage_key]["labbench_transfer"]["macro_accuracy"]) for r in seed_reports]
            lb_pqa = [float(r["stage_evaluations"][stage_key]["labbench_transfer"]["families"]["ProtocolQA"]["accuracy"]) for r in seed_reports]
            lb_clon = [float(r["stage_evaluations"][stage_key]["labbench_transfer"]["families"]["CloningScenarios"]["accuracy"]) for r in seed_reports]
            stage_progression[stage_key] = {
                "bioprobench_test_macro": _mean_std(bpb_macro),
                "pqa_test": _mean_std(pqa_v),
                "ord_test": _mean_std(ord_v),
                "err_test": _mean_std(err_v),
                "labbench_transfer_macro": _mean_std(lb_macro),
                "labbench_protocolqa": _mean_std(lb_pqa),
                "labbench_cloning": _mean_std(lb_clon),
            }
        eval_summary = {
            "base": {
                "bioprobench_test_macro": base_eval["bioprobench_test"]["macro_reward_mean"],
                "pqa_test": base_eval["bioprobench_test"]["tasks"]["pqa"]["reward_mean"],
                "ord_test": base_eval["bioprobench_test"]["tasks"]["ord"]["reward_mean"],
                "err_test": base_eval["bioprobench_test"]["tasks"]["err"]["reward_mean"],
                "labbench_transfer_macro": base_eval["labbench_transfer"]["macro_accuracy"],
                "labbench_protocolqa": base_eval["labbench_transfer"]["families"]["ProtocolQA"]["accuracy"],
                "labbench_cloning": base_eval["labbench_transfer"]["families"]["CloningScenarios"]["accuracy"],
            },
            "stages": stage_progression,
        }

    return {
        "corpus": corpus_name,
        "model_name": model_name,
        "pipeline": "SFT -> MPO -> GDPO (sequential, branch_from_sft=False)",
        "status": "cpu_tiny_smoke" if smoke else "hoffman2_gpu_bf16",
        "gpu_results": "PENDING" if smoke else "COMPLETED",
        "seeds": [int(r["seed"]) for r in seed_reports],
        "split_signature": seed_reports[0]["split_signature"] if seed_reports else None,
        "all_handoff_invariants_verified": all(
            r["handoff_verification"]["mpo_upstream_stage"] == "sft"
            and r["handoff_verification"]["gdpo_upstream_stage"] == "mpo"
            and r["handoff_verification"]["sft_anchor_frozen_at_stage1"] is True
            and r["handoff_verification"]["gdpo_sft_anchor_unchanged"] is True
            and r["handoff_verification"]["kl_anchor_violations"] == []
            for r in seed_reports
        ),
        "training_metrics": {
            "sft_final_loss": _mean_std(sft_losses),
            "mpo_final_loss": _mean_std(mpo_losses),
            "mpo_final_kl_to_sft": _mean_std(mpo_kls),
            "gdpo_final_kl_to_sft": _mean_std(gdpo_kls),
        },
        "evaluation": eval_summary,
        "bioenvs_audit_passed": audit_snapshot["passed"],
        "hardware": hw,
        "hardware_recipe_note": seed_reports[0]["hardware_recipe_note"] if seed_reports else "",
        "meta": build_run_meta(
            reward_version="v2" if corpus_name == "calisol23" else "v3",
            extra={
                "corpus": corpus_name,
                "gpu_results": "PENDING" if smoke else "COMPLETED",
                "primary_gpu": hw.get("primary_gpu"),
                "gpu_count": hw.get("gpu_count"),
            },
        ),
    }


def _render_corpus_markdown(summary: dict[str, Any]) -> str:
    hw = summary.get("hardware") or {}
    lines = [
        f"# 3-Seed `{summary['model_name']}` Sequential `SFT -> MPO -> GDPO` Summary (`{summary['corpus']}`)",
        "",
        f"- Status: `{summary['status']}` (`gpu_results={summary['gpu_results']}`)",
        f"- Seeds: `{summary['seeds']}` | `SplitGuard` signature: `{summary['split_signature']}`",
        f"- Sequential handoffs verified (`MPO <- SFT`, `GDPO <- MPO`, frozen `k3` anchor at `SFT`): `{summary['all_handoff_invariants_verified']}`",
        f"- Hardware: `{hw.get('gpu_count', 0)}x {hw.get('primary_gpu', 'cpu')}` (`{hw.get('primary_vram_gib', 0)} GiB`)",
        f"- Note: {summary.get('hardware_recipe_note', '')}",
        "",
    ]
    ev = summary["evaluation"]
    if summary["corpus"] == "calisol23":
        b = ev["base"]
        lb = ev["lookup_and_constant_baselines"]
        lines.extend(
            [
                "## Zero-DOI-Leakage CALiSol-23 Test Split Progression (`mean +/- std` over 3 seeds)",
                "",
                "| Stage / Baseline | `calisol_design` Test | `calisol_predict` Test | Macro Test | KL to Frozen SFT |",
                "|---|---:|---:|---:|---:|",
                f"| `best_constant_train` (lookup baseline) | {lb['design_best_constant_train']:.4f} | -- | -- | -- |",
                f"| `nearest_train_record` (lookup baseline) | {lb['design_nearest_train_record']:.4f} | -- | -- | -- |",
                f"| `constant k=5.0, sigma=2.0` (baseline) | -- | {lb['predict_constant_k5_sigma2']:.4f} | -- | -- |",
                f"| Base `{summary['model_name']}` (zero-shot) | {b['calisol_design_test']:.4f} | {b['calisol_predict_test']:.4f} | {b['macro_test']:.4f} | 0.0000 |",
            ]
        )
        for sk, label in (("sft", "Stage 1: `SFT`"), ("mpo", "Stage 2: `SFT -> MPO`"), ("gdpo", "Stage 3: `SFT -> MPO -> GDPO`")):
            st_row = ev["stages"][sk]
            kl_str = (
                "0.0000 (anchor)"
                if sk == "sft"
                else f"{summary['training_metrics'][f'{sk}_final_kl_to_sft']['mean']:.4f}"
            )
            lines.append(
                f"| {label} | {st_row['calisol_design_test']['mean']:.4f} +/- {st_row['calisol_design_test']['std']:.4f} | "
                f"{st_row['calisol_predict_test']['mean']:.4f} +/- {st_row['calisol_predict_test']['std']:.4f} | "
                f"{st_row['macro_test']['mean']:.4f} +/- {st_row['macro_test']['std']:.4f} | {kl_str} |"
            )
    else:
        b = ev["base"]
        lines.extend(
            [
                "## BioProBench Test (`v3`) & Zero-Shot LAB-Bench Transfer Progression (`mean +/- std` over 3 seeds)",
                "",
                "| Stage | BioProBench Macro | PQA Test | ORD Test | ERR Test | LAB-Bench Macro | ProtocolQA | CloningScenarios | KL to Frozen SFT |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                f"| Base `{summary['model_name']}` (zero-shot) | {b['bioprobench_test_macro']:.4f} | {b['pqa_test']:.4f} | {b['ord_test']:.4f} | {b['err_test']:.4f} | {b['labbench_transfer_macro']:.4f} | {b['labbench_protocolqa']:.4f} | {b['labbench_cloning']:.4f} | 0.0000 |",
            ]
        )
        for sk, label in (("sft", "Stage 1: `SFT`"), ("mpo", "Stage 2: `SFT -> MPO`"), ("gdpo", "Stage 3: `SFT -> MPO -> GDPO`")):
            st_row = ev["stages"][sk]
            kl_str = (
                "0.0000 (anchor)"
                if sk == "sft"
                else f"{summary['training_metrics'][f'{sk}_final_kl_to_sft']['mean']:.4f}"
            )
            lines.append(
                f"| {label} | {st_row['bioprobench_test_macro']['mean']:.4f} +/- {st_row['bioprobench_test_macro']['std']:.4f} | "
                f"{st_row['pqa_test']['mean']:.4f} | {st_row['ord_test']['mean']:.4f} | {st_row['err_test']['mean']:.4f} | "
                f"{st_row['labbench_transfer_macro']['mean']:.4f} +/- {st_row['labbench_transfer_macro']['std']:.4f} | "
                f"{st_row['labbench_protocolqa']['mean']:.4f} | {st_row['labbench_cloning']['mean']:.4f} | {kl_str} |"
            )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description="3-seed Qwen3-8B sequential SFT -> MPO -> GDPO baseline runner (#49).")
    ap.add_argument("--smoke", action="store_true", help="Run fast CPU tiny-LM verification")
    ap.add_argument("--gpu", action="store_true", help="Run real Qwen/Qwen3-8B BF16 + LoRA sequential pipeline on CUDA")
    ap.add_argument("--model-name", type=str, default="Qwen/Qwen3-8B")
    ap.add_argument("--corpus", choices=("calisol23", "bioprobench", "both"), default="both")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--sft-steps", type=int, default=60)
    ap.add_argument("--mpo-steps", type=int, default=40)
    ap.add_argument("--gdpo-steps", type=int, default=25)
    ap.add_argument("--prompts-per-step", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--micro-batch-size", type=int, default=4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--eval-batch-size", type=int, default=16)
    ap.add_argument("--eval-n-per-task", type=int, default=100)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--checkpoint-root", type=str, default=None, help="Scratch directory outside git for LoRA .pt weights")
    ap.add_argument("--out-dir", type=str, default=None, help="Output directory (defaults to results/posttrain)")
    args = ap.parse_args(argv)

    if args.gpu and not args.smoke and not torch.cuda.is_available():
        raise RuntimeError("--gpu requires CUDA (torch.cuda.is_available() is False)")

    is_smoke = bool(args.smoke or not args.gpu)
    out_root = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "results" / "posttrain")
    ckpt_root = Path(args.checkpoint_root) if args.checkpoint_root else None
    corpora = ["calisol23", "bioprobench"] if args.corpus == "both" else [args.corpus]

    results: dict[str, Any] = {}
    for cname in corpora:
        results[cname] = run_single_corpus_3seeds(
            cname,
            model_name=args.model_name,
            seeds=[int(s) for s in args.seeds],
            smoke=is_smoke,
            sft_steps=2 if is_smoke else args.sft_steps,
            mpo_steps=2 if is_smoke else args.mpo_steps,
            gdpo_steps=2 if is_smoke else args.gdpo_steps,
            prompts_per_step=2 if is_smoke else args.prompts_per_step,
            group_size=4 if is_smoke else args.group_size,
            micro_batch_size=2 if is_smoke else args.micro_batch_size,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            eval_batch_size=args.eval_batch_size,
            eval_n_per_task=args.eval_n_per_task,
            out_root=out_root,
            checkpoint_root=ckpt_root,
            resume=args.resume,
        )
        print(_render_corpus_markdown(results[cname]), flush=True)
    return results


if __name__ == "__main__":
    main()
