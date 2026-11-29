"""3-Seed 6-Method Branched Head-to-Head Post-Training Benchmark (`SFT` -> `{DPO, MPO, TROPD, PPO-VAPO, GRPO-GDPO}`).

Executes a controlled apples-to-apples comparison across all 6 post-training methods implemented in `labrl`:
  - Stage 1 Anchor: `SFTStage` (BF16 + PEFT LoRA `r=16, alpha=32`, frozen as strict `k3` KL reference)
  - Branch 2a: `DPOStage` (offline preference pairs + SFT anchor)
  - Branch 2b: `MPOStage` (hybrid DPO + BCO unpaired EMA `reward_shift` + SFT)
  - Branch 2c: `TROPDStage` (online trust-region proximal distillation + task reward)
  - Branch 2d: `PPOStage` (causal FP32 value head + VAPO length-adaptive GAE lambda + positive NLL)
  - Branch 2e: `GRPOStage` (GDPO multi-channel + DAPO dynamic resampling + `<think>` Z-MAD length control)

Evaluated across 3 seeds (`[0, 1, 2]`) on:
  1. `calisol23` (zero-DOI-leakage `calisol_design` + `calisol_predict` test split + lookup baselines)
  2. `bioprobench` (`PQA + ORD + ERR` `v3` test split + zero-shot `LAB-Bench` `ProtocolQA` & `CloningScenarios`)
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
from labrl import (  # noqa: E402
    DPOStage,
    GRPOStage,
    MPOStage,
    PPOStage,
    PostTrainPipeline,
    SFTStage,
    TROPDStage,
)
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

ALL_STAGE_NAMES = ("sft", "dpo", "mpo", "tropd", "ppo", "grpo")


def _evaluate_corpus(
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
            n_design=2 if smoke else 22,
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
    return {"bioprobench_test": bpb, "labbench_transfer": lb}


def _evaluate_base_once(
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
        return _evaluate_corpus(
            corpus_name, m0, tok0, smoke=True, eval_batch_size=2, eval_n_per_task=2, chat_template=False
        )
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    tok0 = AutoTokenizer.from_pretrained(model_name)
    if tok0.pad_token_id is None:
        tok0.pad_token = tok0.eos_token
    model0 = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
    model0.eval()
    if torch.cuda.is_available():
        model0 = model0.to("cuda")
    ev = _evaluate_corpus(
        corpus_name,
        model0,
        tok0,
        smoke=False,
        eval_batch_size=eval_batch_size,
        eval_n_per_task=eval_n_per_task,
        chat_template=True,
    )
    del model0
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return ev


def _mean_std(vals: list[float]) -> dict[str, float]:
    return {
        "mean": round(float(st.mean(vals)), 4) if vals else 0.0,
        "std": round(float(st. pstdev(vals)), 4) if len(vals) > 1 else 0.0,
    }


def _render_summary_md(corpus_name: str, summary: dict[str, Any]) -> str:
    hw = summary["hardware"]
    gpu_name = hw.get("primary_gpu") or hw.get("gpu_name") or "CPU"
    vram_gib = hw.get("primary_vram_gib", hw.get("vram_gib", 0.0))
    cuda_ver = hw.get("cuda_runtime_version") or hw.get("cuda_version")
    node_info = f", Slurm `{hw['slurm_nodelist']}` job `{hw['slurm_job_id']}`" if hw.get("slurm_nodelist") else ""
    lines = [
        f"# 6-Method Branched Post-Training GPU Benchmark — `{corpus_name}` (`{summary['model_name']}`)",
        "",
        f"- **Hardware**: `{gpu_name}` (`{vram_gib} GiB` VRAM, CUDA `{cuda_ver}`, PyTorch `{hw.get('torch_version')}`{node_info})",
        f"- **Seeds**: `{summary['seeds']}` | **Handoff Invariant**: All 5 downstream branches (`dpo`, `mpo`, `tropd`, `ppo`, `grpo`) fork from the identical per-seed frozen `SFT` checkpoint (`branch_from_sft=True`).",
        "",
    ]
    base = summary["base_eval"]
    agg = summary["aggregated"]
    if corpus_name == "calisol23":
        cal_baselines = base["calisol_design"].get("baselines", {})
        best_const = cal_baselines.get(
            "best_constant_train",
            base["calisol_design"].get("best_constant_train_baseline", 0.0),
        )
        nearest_tr = cal_baselines.get(
            "nearest_train_record",
            base["calisol_design"].get("nearest_train_record_baseline", 0.0),
        )
        pred_const = base["calisol_predict"].get("baselines", {}).get("constant_k5_sigma2", 0.0)
        lines.extend([
            "| Method | `calisol_design` Test (`mean +/- std`) | `calisol_predict` Test (`mean +/- std`) | Macro Test (`mean +/- std`) | Mean KL to Frozen SFT |",
            "|---|---:|---:|---:|---:|",
            f"| `best_constant_train` / `k=5,sigma=2` (lookup) | `{best_const:.4f}` | `{pred_const:.4f}` | -- | -- |",
            f"| `nearest_train_record` (lookup) | `{nearest_tr:.4f}` | -- | -- | -- |",
            f"| Base `{summary['model_name']}` | `{base['calisol_design']['reward_mean']:.4f}` | `{base['calisol_predict']['reward_mean']:.4f}` | `{base['macro_reward_mean']:.4f}` | `0.0000` |",
        ])
        for m in ALL_STAGE_NAMES:
            row = agg[m]
            lines.append(
                f"| `{m}` | `{row['design']['mean']:.4f} +/- {row['design']['std']:.4f}` | "
                f"`{row['predict']['mean']:.4f} +/- {row['predict']['std']:.4f}` | "
                f"`{row['macro']['mean']:.4f} +/- {row['macro']['std']:.4f}` | `{row['kl_to_sft']['mean']:.4f}` |"
            )
    else:
        bpb0 = base["bioprobench_test"]
        lb0 = base["labbench_transfer"]
        lines.extend([
            "| Method | BioProBench Macro (`mean +/- std`) | PQA | ORD | ERR | LAB-Bench Transfer (`mean +/- std`) | ProtocolQA | CloningScenarios | Mean KL to Frozen SFT |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            f"| Base `{summary['model_name']}` | `{bpb0['macro_reward_mean']:.4f}` | `{bpb0['tasks']['pqa']['reward_mean']:.4f}` | "
            f"`{bpb0['tasks']['ord']['reward_mean']:.4f}` | `{bpb0['tasks']['err']['reward_mean']:.4f}` | "
            f"`{lb0['macro_accuracy']:.4f}` | `{lb0['families']['ProtocolQA']['accuracy']:.4f}` | "
            f"`{lb0['families']['CloningScenarios']['accuracy']:.4f}` | `0.0000` |",
        ])
        for m in ALL_STAGE_NAMES:
            row = agg[m]
            lines.append(
                f"| `{m}` | `{row['bpb_macro']['mean']:.4f} +/- {row['bpb_macro']['std']:.4f}` | "
                f"`{row['pqa']['mean']:.4f}` | `{row['ord']['mean']:.4f}` | `{row['err']['mean']:.4f}` | "
                f"`{row['lb_macro']['mean']:.4f} +/- {row['lb_macro']['std']:.4f}` | "
                f"`{row['protocolqa']['mean']:.4f}` | `{row['cloning']['mean']:.4f}` | `{row['kl_to_sft']['mean']:.4f}` |"
            )
    lines.append("")
    return "\n".join(lines)


def run_corpus_6methods(
    corpus_name: str,
    *,
    model_name: str,
    seeds: list[int],
    smoke: bool,
    sft_steps: int,
    pref_steps: int,
    rl_steps: int,
    prompts_per_step: int,
    group_size: int,
    eval_batch_size: int,
    eval_n_per_task: int,
    out_root: Path,
    checkpoint_root: Path,
    resume: bool,
) -> dict[str, Any]:
    slug = model_name.split("/")[-1].lower().replace("-", "_")
    corpus_dir = out_root / (f"smoke_6m_{corpus_name}" if smoke else f"{slug}_6method_branched_{corpus_name}")
    corpus_dir.mkdir(parents=True, exist_ok=True)

    audit_snapshot = run_bioenvs_audit_snapshot(n=100 if smoke else 200)
    (corpus_dir / "bioenvs_audit.json").write_text(json.dumps(audit_snapshot, indent=2) + "\n", encoding="utf-8")

    base_path = corpus_dir / "base_eval.json"
    if resume and base_path.exists():
        base_eval = json.loads(base_path.read_text(encoding="utf-8"))
    else:
        base_eval = _evaluate_base_once(
            corpus_name,
            model_name,
            smoke=smoke,
            eval_batch_size=eval_batch_size,
            eval_n_per_task=eval_n_per_task,
        )
        base_path.write_text(json.dumps(base_eval, indent=2) + "\n", encoding="utf-8")

    gdpo_weights = CALISOL_GDPO_WEIGHTS if corpus_name == "calisol23" else BIOPROBENCH_GDPO_WEIGHTS
    max_new_toks = 160 if corpus_name == "calisol23" else 192
    seed_reports: list[dict[str, Any]] = []

    for seed in seeds:
        seed_dir = corpus_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        rep_path = seed_dir / "seed_report.json"
        if resume and rep_path.exists():
            cached = json.loads(rep_path.read_text(encoding="utf-8"))
            if cached.get("status") in ("COMPLETED", "cpu_smoke"):
                print(f"[6M:{corpus_name}] Resuming cached seed {seed}", flush=True)
                seed_reports.append(cached)
                continue

        t0 = time.time()
        stage_evals: dict[str, Any] = {}

        def _stage_hook(stage_name: str, m_stage: Any, tok_stage: Any) -> dict[str, Any]:
            ev = _evaluate_corpus(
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

        ckpt_seed_dir = checkpoint_root / corpus_name / f"seed_{seed}"
        ckpt_seed_dir.mkdir(parents=True, exist_ok=True)
        engine = TorchLocalEngine(
            smoke=smoke,
            checkpoint_root=ckpt_seed_dir,
            lora_only_checkpoints=not smoke,
            gradient_checkpointing=not smoke,
            chat_template=not smoke,
            enable_thinking=False,
            eval_batch_size=eval_batch_size,
            stage_eval_hook=_stage_hook,
        )

        stages = [
            SFTStage(
                steps=sft_steps,
                batch_size=4,
                lr=2e-5,
                use_lora=not smoke,
                lora_r=16,
                lora_alpha=32,
                max_length=1280,
                dataset_limit=256,
            ),
            DPOStage(
                steps=pref_steps,
                batch_size=4,
                lr=5e-6,
                beta=0.10,
                sft_coef=0.10,
                max_length=1280,
                dataset_limit=256,
            ),
            MPOStage(
                steps=pref_steps,
                batch_size=4,
                lr=5e-6,
                beta=0.10,
                preference_weight=1.0,
                bco_weight=0.8,
                sft_weight=0.2,
                max_length=1280,
                dataset_limit=256,
            ),
            TROPDStage(
                steps=rl_steps,
                lr=1e-6,
                proximal_alpha=0.50,
                distill_weight=0.60,
                task_reward_weight=0.40,
                group_size=group_size,
                prompts_per_step=prompts_per_step,
                batched_group=not smoke,
                max_new_tokens=max_new_toks,
                dataset_limit=64,
            ),
            PPOStage(
                steps=rl_steps,
                lr=1e-6,
                kl_coef=0.02,
                clip_range=(0.20, 0.20),
                vapo_length_adaptive_lam=True,
                positive_nll_coef=0.05,
                group_size=group_size,
                prompts_per_step=prompts_per_step,
                batched_group=not smoke,
                max_new_tokens=max_new_toks,
                dataset_limit=64,
            ),
            GRPOStage(
                steps=rl_steps,
                lr=1e-6,
                kl_coef=0.01,
                clip_range=(0.20, 0.28),
                advantage="gdpo",
                gdpo_weights=gdpo_weights,
                dynamic_sampling=not smoke,
                dynamic_sampling_max_rounds=2,
                reasoning_length_coef=0.05,
                group_size=group_size,
                prompts_per_step=prompts_per_step,
                micro_batch_size=8,
                batched_group=not smoke,
                max_new_tokens=max_new_toks,
                dataset_limit=64,
            ),
        ]

        pipe = PostTrainPipeline(
            corpus=corpus_name,
            stages=stages,
            base_model="tiny" if smoke else model_name,
            engine=engine,
            smoke=smoke,
            branch_from_sft=True,
            seed=seed,
        )
        manifest = pipe.run(output_dir=seed_dir)

        # Verify all 5 downstream branches forked cleanly from Stage 1 SFT
        handoff_ok = all(
            manifest.artifacts[m].metrics.get("upstream_stage") == "sft"
            and manifest.artifacts[m].metrics.get("reference_unchanged", True) is True
            for m in ("dpo", "mpo", "tropd", "ppo", "grpo")
        )
        if not handoff_ok:
            raise RuntimeError(f"Branched SFT handoff verification failed on {corpus_name} seed={seed}")

        rep = {
            "status": "cpu_smoke" if smoke else "COMPLETED",
            "corpus": corpus_name,
            "model_name": model_name,
            "seed": seed,
            "seconds": round(time.time() - t0, 2),
            "branched_sft_handoff_verified": handoff_ok,
            "stage_metrics": {k: dict(v.metrics) for k, v in manifest.artifacts.items()},
            "stage_evaluations": stage_evals,
        }
        rep_path.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")

        # Free GPU memory before next seed
        for art in manifest.artifacts.values():
            art.model = None
            art.sft_reference = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        seed_reports.append(rep)

    # Aggregate across seeds
    aggregated: dict[str, Any] = {}
    for m in ALL_STAGE_NAMES:
        kls = [float(r["stage_metrics"][m].get("final_kl_to_sft", 0.0)) for r in seed_reports]
        if corpus_name == "calisol23":
            des = [float(r["stage_evaluations"][m]["calisol_design"]["reward_mean"]) for r in seed_reports]
            pred = [float(r["stage_evaluations"][m]["calisol_predict"]["reward_mean"]) for r in seed_reports]
            mac = [float(r["stage_evaluations"][m]["macro_reward_mean"]) for r in seed_reports]
            aggregated[m] = {
                "design": _mean_std(des),
                "predict": _mean_std(pred),
                "macro": _mean_std(mac),
                "kl_to_sft": _mean_std(kls),
            }
        else:
            bpb_m = [float(r["stage_evaluations"][m]["bioprobench_test"]["macro_reward_mean"]) for r in seed_reports]
            pqa = [float(r["stage_evaluations"][m]["bioprobench_test"]["tasks"]["pqa"]["reward_mean"]) for r in seed_reports]
            ord_s = [float(r["stage_evaluations"][m]["bioprobench_test"]["tasks"]["ord"]["reward_mean"]) for r in seed_reports]
            err_s = [float(r["stage_evaluations"][m]["bioprobench_test"]["tasks"]["err"]["reward_mean"]) for r in seed_reports]
            lb_m = [float(r["stage_evaluations"][m]["labbench_transfer"]["macro_accuracy"]) for r in seed_reports]
            pqa_lb = [float(r["stage_evaluations"][m]["labbench_transfer"]["families"]["ProtocolQA"]["accuracy"]) for r in seed_reports]
            clon_lb = [float(r["stage_evaluations"][m]["labbench_transfer"]["families"]["CloningScenarios"]["accuracy"]) for r in seed_reports]
            aggregated[m] = {
                "bpb_macro": _mean_std(bpb_m),
                "pqa": _mean_std(pqa),
                "ord": _mean_std(ord_s),
                "err": _mean_std(err_s),
                "lb_macro": _mean_std(lb_m),
                "protocolqa": _mean_std(pqa_lb),
                "cloning": _mean_std(clon_lb),
                "kl_to_sft": _mean_std(kls),
            }

    summary = {
        "corpus": corpus_name,
        "model_name": model_name,
        "seeds": seeds,
        "run_meta": build_run_meta(extra={"seeds": seeds, "corpus": corpus_name, "methods": list(ALL_STAGE_NAMES)}),
        "hardware": collect_gpu_hardware_info(),
        "base_eval": base_eval,
        "aggregated": aggregated,
    }
    (corpus_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (corpus_dir / "summary.md").write_text(_render_summary_md(corpus_name, summary), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description="Run 3-seed 6-method branched SFT->{DPO,MPO,TROPD,PPO,GRPO} GPU benchmark.")
    ap.add_argument("--corpora", nargs="+", default=["calisol23", "bioprobench"], choices=("calisol23", "bioprobench"))
    ap.add_argument("--model-name", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--sft-steps", type=int, default=80)
    ap.add_argument("--pref-steps", type=int, default=60)
    ap.add_argument("--rl-steps", type=int, default=25)
    ap.add_argument("--prompts-per-step", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--eval-batch-size", type=int, default=16)
    ap.add_argument("--eval-n-per-task", type=int, default=100)
    ap.add_argument("--out-root", default="results/posttrain")
    ap.add_argument("--checkpoint-root", default="outputs/checkpoints_6method")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args(argv)

    out_root = Path(args.out_root).resolve()
    ckpt_root = Path(args.checkpoint_root).resolve()
    res: dict[str, Any] = {}
    for c in args.corpora:
        res[c] = run_corpus_6methods(
            c,
            model_name=args.model_name,
            seeds=[0] if args.smoke else list(args.seeds),
            smoke=args.smoke,
            sft_steps=2 if args.smoke else args.sft_steps,
            pref_steps=2 if args.smoke else args.pref_steps,
            rl_steps=2 if args.smoke else args.rl_steps,
            prompts_per_step=2 if args.smoke else args.prompts_per_step,
            group_size=2 if args.smoke else args.group_size,
            eval_batch_size=2 if args.smoke else args.eval_batch_size,
            eval_n_per_task=4 if args.smoke else args.eval_n_per_task,
            out_root=out_root,
            checkpoint_root=ckpt_root,
            resume=not args.no_resume,
        )
    return res


if __name__ == "__main__":
    main()
