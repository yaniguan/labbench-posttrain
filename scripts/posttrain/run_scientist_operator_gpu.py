"""Execute the complete Scientist & Operator GPU training + held-out evaluation suites on `data/v0`.

Covers all 15 previously unexecuted A100/datacenter-GPU jobs from `configs/scientist/*_a100.yaml`
and `configs/operator/*_a100.yaml` (plus second robot `lerobot/droid_100` for BC & World Model),
followed by held-out `data/v0/tasks/sft_test.jsonl` evaluation comparing Base vs SFT / DPO / ORPO /
GRPO / Distilled Student, archiving compact JSON & Markdown results + SHA-256 checkpoint receipts
under `results/scientist_operator/` while keeping multi-gigabyte weights on scratch storage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common.run_meta import build_run_meta  # noqa: E402
from posttrain.gpu_eval import collect_gpu_hardware_info  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _artifact_receipts(run_dir: Path) -> list[dict[str, Any]]:
    receipts: list[dict[str, Any]] = []
    for ext in ("*.pt", "*.safetensors", "adapter_config.json", "config.json"):
        for p in sorted(run_dir.rglob(ext)):
            if p.is_file():
                receipts.append({
                    "relpath": p.relative_to(run_dir).as_posix(),
                    "bytes": p.stat().st_size,
                    "sha256": _sha256_file(p),
                })
    return receipts


def _run_job(
    *,
    name: str,
    cmd: list[str],
    run_dir: Path,
    force: bool = False,
) -> dict[str, Any]:
    receipt_file = run_dir / "job_receipt.json"
    if receipt_file.exists() and not force:
        cached = json.loads(receipt_file.read_text(encoding="utf-8"))
        if cached.get("returncode") == 0:
            print(f"[SKIP-CACHED] {name} ({cached.get('seconds', 0):.1f}s)", flush=True)
            return cached

    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "stdout_stderr.log"
    print(f"[START] {name}: {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT), str(REPO_ROOT / "src")])
    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, cwd=REPO_ROOT, stdout=lf, stderr=subprocess.STDOUT, env=env)
    elapsed = round(time.perf_counter() - t0, 2)

    metrics = None
    for mf_name in ("train_metrics.json", "metrics.json"):
        mf = run_dir / mf_name
        if mf.exists():
            metrics = json.loads(mf.read_text(encoding="utf-8"))
            break

    profiles: dict[str, Any] = {}
    for pf in sorted(run_dir.glob("**/profile/summary.json")):
        profiles[pf.relative_to(run_dir).as_posix()] = json.loads(pf.read_text(encoding="utf-8"))

    step_losses: list[float] = []
    for sf in sorted(run_dir.glob("**/profile/steps.jsonl")):
        for line in sf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if "loss" in obj and isinstance(obj["loss"], (int, float)):
                step_losses.append(float(obj["loss"]))

    payload: dict[str, Any] = {
        "name": name,
        "command": cmd[1:],
        "returncode": proc.returncode,
        "seconds": elapsed,
        "first_loss": step_losses[0] if step_losses else None,
        "final_loss": (
            float(metrics["train_loss"])
            if isinstance(metrics, dict) and isinstance(metrics.get("train_loss"), (int, float))
            else (step_losses[-1] if step_losses else None)
        ),
        "n_logged_steps": len(step_losses),
        "loss_curve_sample": step_losses[:: max(1, len(step_losses) // 25)] if step_losses else [],
        "metrics": {k: v for k, v in (metrics or {}).items() if k not in ("log", "profile")},
        "profiles": profiles,
        "artifact_receipts": _artifact_receipts(run_dir),
    }
    if proc.returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
        print(f"[FAIL] {name} (rc={proc.returncode}, {elapsed:.1f}s):\n{tail}", flush=True)
        payload["error_tail"] = tail
        raise RuntimeError(f"GPU job {name!r} failed with exit code {proc.returncode}")

    receipt_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"[DONE] {name} in {elapsed:.1f}s | first_loss={payload['first_loss']} -> final_loss={payload['final_loss']}",
        flush=True,
    )
    return payload


def _run_eval_llm(
    *,
    py: str,
    label: str,
    model_name: str,
    adapter_dir: Path | None,
    out_json: Path,
    n_per_task: int,
    max_new: int,
    smoke: bool,
    force: bool = False,
) -> dict[str, Any]:
    if out_json.exists() and not force:
        return json.loads(out_json.read_text(encoding="utf-8"))
    out_json.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        py,
        "scripts/eval_llm.py",
        "--model",
        model_name,
        "--n",
        str(2 if smoke else n_per_task),
        "--max_new",
        str(16 if smoke else max_new),
        "--out",
        str(out_json),
    ]
    if adapter_dir is not None and adapter_dir.exists():
        cmd.extend(["--adapter", str(adapter_dir)])
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT), str(REPO_ROOT / "src")])
    print(f"[EVAL] {label}: {' '.join(cmd[1:])}", flush=True)
    proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"eval_llm failed on {label}:\n{proc.stdout}\n{proc.stderr}")
    data = json.loads(out_json.read_text(encoding="utf-8"))
    data["label"] = label
    out_json.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def build_track_markdown(track: str, summary: dict[str, Any]) -> str:
    hw = summary["hardware"]
    gpu_name = hw.get("primary_gpu") or hw.get("gpu_name") or "CPU"
    vram_gib = hw.get("primary_vram_gib", hw.get("vram_gib", 0.0))
    cuda_ver = hw.get("cuda_runtime_version") or hw.get("cuda_version")
    node_info = f", Slurm `{hw['slurm_nodelist']}` job `{hw['slurm_job_id']}`" if hw.get("slurm_nodelist") else ""
    lines = [
        f"# {track.capitalize()} Track Real GPU Results (`data/v0`)",
        "",
        f"- **Device**: `{gpu_name}` (`{vram_gib} GiB` VRAM, CUDA `{cuda_ver}`, PyTorch `{hw.get('torch_version')}`{node_info})",
        f"- **Scratch Checkpoint Root**: `{summary['scratch_dir']}` (SHA-256 receipts archived; raw weights kept outside git)",
        "",
        "## 1. Training Jobs Summary",
        "",
        "| Job | Walltime (s) | Logged Steps | First Loss | Final Loss | Key Held-Out / Eval Metric |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for j in summary["jobs"]:
        m = j.get("metrics") or {}
        key_note = "--"
        if "molecules" in m:
            mae_gap = (m["molecules"].get("test_mae") or {}).get("gap")
            base_gap = (m["molecules"].get("mean_baseline_mae") or {}).get("gap")
            spec_mse = (m.get("spectra") or {}).get("test_masked_mse")
            key_note = f"QM9 gap MAE `{mae_gap}` (mean base `{base_gap}`), spec MSE `{spec_mse}`"
        elif "mol_text" in m:
            r1 = (m["mol_text"] or {}).get("recall@1")
            r5 = (m["mol_text"] or {}).get("recall@5")
            sr1 = (m.get("spectrum_text") or {}).get("recall@1")
            key_note = f"mol R@1 `{r1}` / R@5 `{r5}`, spec R@1 `{sr1}`"
        elif "test_answer_nll" in m:
            key_note = f"held-out soft-token NLL `{m['test_answer_nll']}`"
        elif "first" in m and "last" in m:
            key_note = f"KL `{m['first'].get('kl')} -> {m['last'].get('kl')}`, CE `{m['first'].get('ce')} -> {m['last'].get('ce')}`"
        elif "eval" in m and isinstance(m["eval"], dict):
            acc = m["eval"].get("eval_accuracy")
            eloss = m["eval"].get("eval_loss")
            key_note = f"RM val acc `{round(acc, 4) if isinstance(acc, float) else acc}`, val loss `{round(eloss, 4) if isinstance(eloss, float) else eloss}`"
        elif "test_mse" in m:
            key_note = f"test MSE `{m['test_mse']}` vs mean baseline `{m.get('mean_baseline_mse')}`"
        elif "rollout_norm_mse" in m:
            key_note = f"10-step rollout MSE `{m['rollout_norm_mse']}` vs copy-state `{m.get('copy_state_baseline')}`"

        fl = f"`{j['first_loss']:.4f}`" if isinstance(j.get("first_loss"), (int, float)) else "--"
        ll = f"`{j['final_loss']:.4f}`" if isinstance(j.get("final_loss"), (int, float)) else "--"
        lines.append(f"| `{j['name']}` | `{j['seconds']:.1f}` | `{j['n_logged_steps']}` | {fl} | {ll} | {key_note} |")

    if summary.get("evaluations"):
        lines.extend([
            "",
            "## 2. Held-Out `data/v0/tasks/sft_test.jsonl` LLM Evaluation",
            "",
            "| Checkpoint | `provenance` Reward | `property_qa` Reward | `outcome` Reward | `protocol2actions` Reward | `safety_failure` Reward | Macro Reward |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for ev in summary["evaluations"]:
            res = ev.get("results") or {}
            vals = []
            cols = []
            for tk in ("provenance", "property_qa", "outcome", "protocol2actions", "safety_failure"):
                rv = (res.get(tk) or {}).get("reward")
                if isinstance(rv, (int, float)):
                    vals.append(float(rv))
                    cols.append(f"`{rv:.4f}`")
                else:
                    cols.append("--")
            macro = f"`{sum(vals) / len(vals):.4f}`" if vals else "--"
            lines.append(f"| `{ev['label']}` | " + " | ".join(cols) + f" | {macro} |")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description="Run complete Scientist & Operator GPU training + held-out eval suites.")
    ap.add_argument("--track", choices=("scientist", "operator", "both"), default="both")
    ap.add_argument("--scratch-dir", default="outputs/gpu_scientist_operator", help="Scratch directory for checkpoints & logs")
    ap.add_argument("--results-dir", default="results/scientist_operator", help="Tracked compact JSON/MD results directory")
    ap.add_argument("--grpo-steps", type=int, default=150, help="TRL GRPO steps on 7B (150 x 16 = 2,400 rollouts)")
    ap.add_argument("--eval-n", type=int, default=60, help="Held-out sft_test.jsonl items per task")
    ap.add_argument("--smoke", action="store_true", help="CPU tiny-model smoke check")
    ap.add_argument("--force", action="store_true", help="Re-run even if cached job_receipt.json exists")
    ap.add_argument("--robot-only", action="store_true", help="For operator track, run BC + WorldModel on toto & droid_100 without 7B LLM suite")
    args = ap.parse_args(argv)

    py = sys.executable
    scratch_root = Path(args.scratch_dir).resolve()
    results_root = Path(args.results_dir).resolve()
    scratch_root.mkdir(parents=True, exist_ok=True)
    results_root.mkdir(parents=True, exist_ok=True)
    cfg_suffix = "smoke" if args.smoke else "a100"
    smoke_flags = ["--smoke"] if args.smoke else []

    tracks = ("scientist", "operator") if args.track == "both" else (args.track,)
    all_summaries: dict[str, Any] = {}

    for track in tracks:
        jobs_out: list[dict[str, Any]] = []
        evals_out: list[dict[str, Any]] = []

        if track == "scientist":
            enc_dir = scratch_root / "scientist_encoders"
            jobs_out.append(_run_job(
                name="scientist_encoders",
                cmd=[py, "scientist/train_encoders.py", f"configs/scientist/encoders_{cfg_suffix}.yaml", *smoke_flags, "--output-dir", str(enc_dir)],
                run_dir=enc_dir,
                force=args.force,
            ))
            align_dir = scratch_root / "scientist_align"
            jobs_out.append(_run_job(
                name="scientist_align",
                cmd=[py, "scientist/train_align.py", f"configs/scientist/align_{cfg_suffix}.yaml", *smoke_flags, "--output-dir", str(align_dir)],
                run_dir=align_dir,
                force=args.force,
            ))
            proj_dir = scratch_root / "scientist_projector"
            proj_overrides = [] if args.smoke else [f"encoder_ckpt={enc_dir / 'mol_encoder.pt'}"]
            jobs_out.append(_run_job(
                name="scientist_projector",
                cmd=[py, "scientist/train_projector.py", f"configs/scientist/projector_{cfg_suffix}.yaml", *proj_overrides, *smoke_flags, "--output-dir", str(proj_dir)],
                run_dir=proj_dir,
                force=args.force,
            ))
            dist_dir = scratch_root / "scientist_distill"
            jobs_out.append(_run_job(
                name="scientist_distill",
                cmd=[py, "scientist/distill.py", f"configs/scientist/distill_{cfg_suffix}.yaml", *smoke_flags, "--output-dir", str(dist_dir)],
                run_dir=dist_dir,
                force=args.force,
            ))
            sft_dir = scratch_root / "scientist_sft"
            jobs_out.append(_run_job(
                name="scientist_sft",
                cmd=[py, "scripts/train_sft.py", f"configs/scientist/sft_{cfg_suffix}.yaml", *smoke_flags, "--output-dir", str(sft_dir)],
                run_dir=sft_dir,
                force=args.force,
            ))
            dpo_dir = scratch_root / "scientist_dpo"
            jobs_out.append(_run_job(
                name="scientist_dpo",
                cmd=[py, "scripts/train_pref.py", f"configs/scientist/dpo_{cfg_suffix}.yaml", *smoke_flags, "--output-dir", str(dpo_dir)],
                run_dir=dpo_dir,
                force=args.force,
            ))
            rm_dir = scratch_root / "scientist_rm"
            jobs_out.append(_run_job(
                name="scientist_rm",
                cmd=[py, "scripts/train_rm.py", f"configs/scientist/rm_{cfg_suffix}.yaml", *smoke_flags, "--output-dir", str(rm_dir)],
                run_dir=rm_dir,
                force=args.force,
            ))
            grpo_dir = scratch_root / "scientist_grpo"
            grpo_ov = [] if args.smoke else [f"max_steps={args.grpo_steps}"]
            jobs_out.append(_run_job(
                name="scientist_grpo",
                cmd=[py, "scripts/train_grpo.py", f"configs/scientist/grpo_{cfg_suffix}.yaml", *grpo_ov, *smoke_flags, "--output-dir", str(grpo_dir)],
                run_dir=grpo_dir,
                force=args.force,
            ))

            if not args.smoke:
                base_7b = "Qwen/Qwen2.5-7B-Instruct"
                base_15b = "Qwen/Qwen2.5-1.5B-Instruct"
                evals_out.append(_run_eval_llm(
                    py=py, label="base_qwen2.5_7b", model_name=base_7b, adapter_dir=None,
                    out_json=scratch_root / "evals" / "base_qwen25_7b.json", n_per_task=args.eval_n, max_new=192, smoke=False, force=args.force,
                ))
                for lbl, adir in (("scientist_sft", sft_dir / "adapter"), ("scientist_dpo", dpo_dir / "adapter"), ("scientist_grpo", grpo_dir / "adapter")):
                    evals_out.append(_run_eval_llm(
                        py=py, label=lbl, model_name=base_7b, adapter_dir=adir,
                        out_json=scratch_root / "evals" / f"{lbl}.json", n_per_task=args.eval_n, max_new=192, smoke=False, force=args.force,
                    ))
                evals_out.append(_run_eval_llm(
                    py=py, label="base_qwen2.5_1.5b", model_name=base_15b, adapter_dir=None,
                    out_json=scratch_root / "evals" / "base_qwen25_15b.json", n_per_task=args.eval_n, max_new=192, smoke=False, force=args.force,
                ))
                evals_out.append(_run_eval_llm(
                    py=py, label="scientist_distill_student_1.5b", model_name=str(dist_dir / "student"), adapter_dir=None,
                    out_json=scratch_root / "evals" / "scientist_distill_student.json", n_per_task=args.eval_n, max_new=192, smoke=False, force=args.force,
                ))

        if track == "operator":
            for robot_slug, robot_repo in (("toto", "lerobot/toto"), ("droid_100", "lerobot/droid_100")):
                bc_dir = scratch_root / f"operator_bc_{robot_slug}"
                jobs_out.append(_run_job(
                    name=f"operator_bc_{robot_slug}",
                    cmd=[py, "operator/train_bc.py", f"configs/operator/bc_{cfg_suffix}.yaml", f"repo={robot_repo}", *smoke_flags, "--output-dir", str(bc_dir)],
                    run_dir=bc_dir,
                    force=args.force,
                ))
                wm_dir = scratch_root / f"operator_wm_{robot_slug}"
                jobs_out.append(_run_job(
                    name=f"operator_wm_{robot_slug}",
                    cmd=[py, "operator/world_model.py", f"configs/operator/wm_{cfg_suffix}.yaml", f"repo={robot_repo}", *smoke_flags, "--output-dir", str(wm_dir)],
                    run_dir=wm_dir,
                    force=args.force,
                ))

            if not args.robot_only:
                op_sft_dir = scratch_root / "operator_sft"
                jobs_out.append(_run_job(
                    name="operator_sft",
                    cmd=[py, "scripts/train_sft.py", f"configs/operator/sft_{cfg_suffix}.yaml", *smoke_flags, "--output-dir", str(op_sft_dir)],
                    run_dir=op_sft_dir,
                    force=args.force,
                ))
                op_dpo_dir = scratch_root / "operator_dpo"
                jobs_out.append(_run_job(
                    name="operator_dpo",
                    cmd=[py, "scripts/train_pref.py", f"configs/operator/dpo_{cfg_suffix}.yaml", *smoke_flags, "--output-dir", str(op_dpo_dir)],
                    run_dir=op_dpo_dir,
                    force=args.force,
                ))
                op_orpo_dir = scratch_root / "operator_orpo"
                jobs_out.append(_run_job(
                    name="operator_orpo",
                    cmd=[py, "scripts/train_pref.py", f"configs/operator/orpo_{cfg_suffix}.yaml", *smoke_flags, "--output-dir", str(op_orpo_dir)],
                    run_dir=op_orpo_dir,
                    force=args.force,
                ))
                op_rm_dir = scratch_root / "operator_rm"
                jobs_out.append(_run_job(
                    name="operator_rm",
                    cmd=[py, "scripts/train_rm.py", f"configs/operator/rm_{cfg_suffix}.yaml", *smoke_flags, "--output-dir", str(op_rm_dir)],
                    run_dir=op_rm_dir,
                    force=args.force,
                ))
                op_grpo_dir = scratch_root / "operator_grpo"
                grpo_ov = [] if args.smoke else [f"max_steps={args.grpo_steps}"]
                jobs_out.append(_run_job(
                    name="operator_grpo",
                    cmd=[py, "scripts/train_grpo.py", f"configs/operator/grpo_{cfg_suffix}.yaml", *grpo_ov, *smoke_flags, "--output-dir", str(op_grpo_dir)],
                    run_dir=op_grpo_dir,
                    force=args.force,
                ))

            if not args.smoke and not args.robot_only:
                base_7b = "Qwen/Qwen2.5-7B-Instruct"
                evals_out.append(_run_eval_llm(
                    py=py, label="base_qwen2.5_7b", model_name=base_7b, adapter_dir=None,
                    out_json=scratch_root / "evals" / "base_qwen25_7b.json", n_per_task=args.eval_n, max_new=192, smoke=False, force=False,
                ))
                for lbl, adir in (
                    ("operator_sft", op_sft_dir / "adapter"),
                    ("operator_dpo", op_dpo_dir / "adapter"),
                    ("operator_orpo", op_orpo_dir / "adapter"),
                    ("operator_grpo", op_grpo_dir / "adapter"),
                ):
                    evals_out.append(_run_eval_llm(
                        py=py, label=lbl, model_name=base_7b, adapter_dir=adir,
                        out_json=scratch_root / "evals" / f"{lbl}.json", n_per_task=args.eval_n, max_new=192, smoke=False, force=args.force,
                    ))

        summary = {
            "track": track,
            "run_meta": build_run_meta(extra={"seed": 0, "track": track, "smoke": args.smoke}),
            "hardware": collect_gpu_hardware_info(),
            "scratch_dir": str(scratch_root),
            "jobs": jobs_out,
            "evaluations": evals_out,
        }
        (results_root / f"{track}_gpu_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (results_root / f"{track}_gpu_summary.md").write_text(build_track_markdown(track, summary), encoding="utf-8")
        all_summaries[track] = summary

    return all_summaries


if __name__ == "__main__":
    main()
