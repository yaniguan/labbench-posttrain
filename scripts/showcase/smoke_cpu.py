"""End-to-end CPU smoke of the showcase pipeline with the repo tiny LM (a code check, not a result).

Steps (each a real CLI call):
1. build a tiny dataset for all skills (build_datasets.py --sizes ...);
2. CPU baselines on the tiny dev split (run_baselines.py);
3. SFT a few steps on the multi-task chat data (train_sft.py --tiny --profile);
4. GRPO a few steps with the true verifiers (train_grpo.py --reward true);
5. GRPO update path: the tiny model is first fitted to a short schema-valid protocol output
   so sampled groups have reward variance under the format-only reward, then a few GRPO
   steps run with --reward format (a random tiny model scores zero on every true-reward
   group, so step 4 alone never reaches the optimizer);
6. check that every per-step JSONL row carries the required telemetry fields;
7. GRPO prompt filter, eval of the GRPO checkpoint, export, and the demo in reference mode;
8. the same true-reward GRPO run with the previous rollout path (``--engine legacy``) to compare
   rollout seconds with the batched engine (``--engine hf``, the CPU default);
9. the closed-loop demo (reference mode and tiny models), live metrics, the profile summary, and
   dry runs of the staged pilot and full run.

Writes results/showcase/smoke_cpu.json. Exit code 1 if any step fails.

    PYTHONPATH=.:src python scripts/showcase/smoke_cpu.py [--work /tmp/showcase_smoke]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "showcase"
SFT_REQUIRED = ("step", "stage", "loss", "grad_norm", "train_s", "tokens_per_s", "gpu_mem_peak_gb")
SFT_EXTRA_REQUIRED = ("lr", "step_time_s", "tokens", "cpu_rss_peak_gb")
GRPO_REQUIRED = (
    "step", "stage", "loss", "reward_mean", "reward_std", "strict_rate", "reward_components", "kl_to_sft", "grad_norm",
    "zero_variance_fraction", "response_len_mean", "truncation_rate", "rollout_s", "score_s", "train_s", "tokens_per_s",
    "gpu_mem_peak_gb",
)
GRPO_EXTRA_REQUIRED = ("fwd_bwd_s", "opt_s", "step_time_s", "trainer_status")
TINY_SIZES = ["train_sft=8", "train_grpo=6", "dev=4", "test_id=3", "test_ood=3"]


def run(cmd: list[str], log: Path, timeout: int = 600) -> dict[str, Any]:
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{ROOT}:{ROOT / 'src'}" + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("OMP_NUM_THREADS", "2")  # the tiny LM gains nothing from more threads; avoids oversubscription
    t0 = time.time()
    with log.open("w") as fh:
        proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT, timeout=timeout)
    return {"cmd": " ".join(str(c) for c in cmd[1:]), "returncode": proc.returncode, "wall_s": round(time.time() - t0, 1), "log": str(log)}


def step_rows(path: Path) -> list[dict[str, Any]]:
    return [r for r in (json.loads(line) for line in path.read_text().splitlines() if line.strip()) if r.get("type") != "run_meta"]


def check_fields(rows: list[dict[str, Any]], required: tuple[str, ...], extra_required: tuple[str, ...]) -> list[str]:
    missing = set()
    for r in rows:
        missing |= {k for k in required if k not in r}
        missing |= {f"extra.{k}" for k in extra_required if k not in (r.get("extra") or {})}
    return sorted(missing)


def format_fit_data(src: Path, dst: Path) -> None:
    """Protocol rows whose reference is the shortest schema-valid output (for the update-path check only)."""
    from labpt.showcase.datasets import load_split, write_jsonl

    for split in ("train_sft", "train_grpo"):
        rows = load_split(src, "protocol", split)
        for r in rows:
            r["reference"] = '{"actions":[]}'
        write_jsonl(dst / "protocol" / f"{split}.jsonl", rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="/tmp/showcase_smoke")
    ap.add_argument("--out", default="results/showcase/smoke_cpu.json")
    ap.add_argument("--keep", action="store_true", help="keep the work directory")
    args = ap.parse_args(argv)
    work = Path(args.work)
    if work.exists():
        shutil.rmtree(work)
    (work / "logs").mkdir(parents=True)
    py = sys.executable
    data, logs = work / "data", work / "logs"
    t_all = time.time()
    steps: dict[str, Any] = {}

    def do(name: str, cmd: list[str], timeout: int = 600) -> bool:
        steps[name] = run([py, *map(str, cmd)], logs / f"{name}.log", timeout)
        ok = steps[name]["returncode"] == 0
        print(f"{'ok  ' if ok else 'FAIL'} {name} ({steps[name]['wall_s']}s)", flush=True)
        return ok

    ok = do("build_datasets", [SCRIPTS / "build_datasets.py", "--out", data, "--sizes", *TINY_SIZES, "--workers", "4"])
    ok &= do("baselines_cpu", [SCRIPTS / "run_baselines.py", "--data", data, "--out", work / "results", "--splits", "dev", "--workers", "2",
                               "--arms", "oracle", "heuristic_regex", "heuristic_threshold", "teacher_search", "naive_grid", "repeat_incumbent"])
    ok &= do("sft", [SCRIPTS / "train_sft.py", "--tiny", "--data", data, "--out", work / "sft", "--steps", "4", "--batch-size", "4",
                     "--max-length", "4096", "--lr", "1e-3", "--profile"])
    grpo_common = ["--tiny", "--sft", work / "sft" / "hf", "--data", data, "--steps", "2", "--prompts-per-step", "2", "--group-size", "4",
                   "--max-new-tokens", "32", "--micro-batch-size", "4"]
    ok &= do("grpo_true_reward", [SCRIPTS / "train_grpo.py", *grpo_common, "--out", work / "grpo", "--engine", "hf"])
    ok &= do("grpo_legacy_engine", [SCRIPTS / "train_grpo.py", *grpo_common, "--out", work / "grpo_legacy", "--engine", "legacy"])
    sys.path[:0] = [str(ROOT), str(ROOT / "src")]
    format_fit_data(data, work / "data_format")
    ok &= do("sft_format_fit", [SCRIPTS / "train_sft.py", "--tiny", "--data", work / "data_format", "--skills", "protocol",
                                "--out", work / "sft_format", "--steps", "60", "--batch-size", "4", "--max-length", "4096", "--lr", "3e-3"])
    ok &= do("grpo_update_path", [SCRIPTS / "train_grpo.py", "--tiny", "--sft", work / "sft_format" / "hf", "--data", work / "data_format",
                                  "--skills", "protocol", "--reward", "format", "--out", work / "grpo_format", "--steps", "3",
                                  "--prompts-per-step", "2", "--group-size", "4", "--max-new-tokens", "24", "--lr", "1e-4",
                                  "--micro-batch-size", "4"])

    checks: dict[str, Any] = {}
    for name, path, req, extra in (
        ("sft_fields", work / "sft" / "steps.jsonl", SFT_REQUIRED, SFT_EXTRA_REQUIRED),
        ("grpo_fields", work / "grpo" / "steps.jsonl", GRPO_REQUIRED, GRPO_EXTRA_REQUIRED),
        ("grpo_update_fields", work / "grpo_format" / "steps.jsonl", GRPO_REQUIRED, GRPO_EXTRA_REQUIRED),
    ):
        rows = step_rows(path) if path.exists() else []
        missing = check_fields(rows, req, extra) if rows else ["<no rows>"]
        checks[name] = {"rows": len(rows), "missing": missing, "pass": not missing}
    upd = step_rows(work / "grpo_format" / "steps.jsonl") if (work / "grpo_format" / "steps.jsonl").exists() else []
    ran = [r for r in upd if (r.get("extra") or {}).get("trainer_status") == "ran"]
    checks["grpo_optimizer_step"] = {
        "steps_with_update": len(ran), "pass": bool(ran),
        "reward_mean": [r["reward_mean"] for r in upd], "kl_to_sft": [r["kl_to_sft"] for r in upd],
        "grad_norm": [r["grad_norm"] for r in upd], "opt_s": [(r.get("extra") or {}).get("opt_s") for r in upd],
    }
    true_rows = step_rows(work / "grpo" / "steps.jsonl") if (work / "grpo" / "steps.jsonl").exists() else []
    checks["grpo_true_reward_scored"] = {"pass": bool(true_rows) and all((r.get("extra") or {}).get("n_scored", 0) > 0 for r in true_rows),
                                         "reward_mean": [r["reward_mean"] for r in true_rows]}
    checks["sft_profile_trace"] = {"pass": (work / "sft" / "profile" / "trace.json").exists()}
    legacy_rows = step_rows(work / "grpo_legacy" / "steps.jsonl") if (work / "grpo_legacy" / "steps.jsonl").exists() else []
    eng = json.loads((work / "grpo" / "summary.json").read_text()).get("engine_status", {}) if (work / "grpo" / "summary.json").exists() else {}
    checks["grpo_engine"] = {
        "pass": eng.get("active") == "hf" and not eng.get("fallbacks") and bool(legacy_rows),
        "engine_status": eng,
        "rollout_s_hf": [r["rollout_s"] for r in true_rows], "rollout_s_legacy": [r["rollout_s"] for r in legacy_rows],
    }

    ok &= do("filter_grpo_prompts", [SCRIPTS / "filter_grpo_prompts.py", "--model", work / "grpo" / "hf", "--data", data, "--n", "2",
                                     "--group-size", "2", "--max-new-tokens", "16", "--out", work / "grpo_filter"])
    ok &= do("eval_checkpoint", [SCRIPTS / "eval.py", "--model", work / "grpo" / "hf", "--tag", "smoke_grpo", "--data", data,
                                 "--split", "dev", "--n", "2", "--out", work / "eval"])
    ok &= do("eval_compare", [SCRIPTS / "eval.py", "--compare", work / "eval" / "smoke_grpo" / "protocol" / "dev.jsonl",
                              work / "results" / "baselines" / "protocol" / "dev" / "oracle.jsonl", "--out", work / "eval"])
    ok &= do("export_checkpoint", [SCRIPTS / "export_checkpoint.py", "--trainer-ckpt", work / "grpo" / "trainer.pt", "--tiny",
                                   "--tiny-context", "4096", "--out", work / "export"])
    ok &= do("demo_reference", [SCRIPTS / "demo.py", "--data", data, "--reference", "--indices", "0", "--splits", "test_ood"])
    ok &= do("demo_models", [SCRIPTS / "demo.py", "--data", data, "--base-model", work / "sft" / "hf", "--trained-model", work / "export",
                             "--indices", "0", "--splits", "test_id", "--skills", "protocol"])
    ok &= do("demo_closed_loop_reference", [SCRIPTS / "demo_closed_loop.py", "--data", data, "--n-scenarios", "2",
                                            "--out", work / "closed_loop_ref"])
    ok &= do("demo_closed_loop_models", [SCRIPTS / "demo_closed_loop.py", "--data", data, "--n-scenarios", "1", "--policies", "teacher",
                                         "--base-model", work / "sft" / "hf", "--trained-model", work / "export", "--out", work / "closed_loop_models"])
    ok &= do("live_metrics", [SCRIPTS / "live_metrics.py", "--stages", work / "stages", "--runs", work, "--out", work / "metrics_live.json",
                              "--gpu-csv", work / "none.csv"])
    ok &= do("profile_summary", [SCRIPTS / "profile_summary.py", "--out", work / "profile", "--runs", work])
    ok &= do("pilot_dry_run", [SCRIPTS / "pilot.py", "--stage", "all", "--dry-run"])
    ok &= do("full_run_dry_run", [SCRIPTS / "full_run.py", "--stage", "full_grpo_s0", "--dry-run"])
    cl = work / "closed_loop_models" / "closed_loop.json"
    checks["closed_loop_models"] = {"pass": cl.exists() and {"base", "trained", "teacher"} <= set(json.loads(cl.read_text())["by_policy"])}
    for name, c in checks.items():
        print(f"{'ok  ' if c['pass'] else 'FAIL'} check {name}", flush=True)
    passed = bool(ok) and all(c["pass"] for c in checks.values())
    report = {"pass": passed, "wall_s": round(time.time() - t_all, 1), "steps": steps, "checks": checks, "work": str(work),
              "note": "tiny random LM on CPU; validates code paths only, not model quality"}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1, default=str))
    print(f"smoke pass={passed} in {report['wall_s']}s -> {args.out}", flush=True)
    if not args.keep and passed:
        shutil.rmtree(work, ignore_errors=True)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
