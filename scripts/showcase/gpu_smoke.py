"""GPU smoke: a few minutes of every GPU code path, run first on a new instance before the expensive stages.

Each step is the real CLI with the pilot's settings (configs/showcase/pilot.yaml: model, LoRA rank,
micro-batch, max length, gradient checkpointing, NVTX, engine) at tiny sizes:

1. ``sft``:  a few LoRA SFT steps on the base model with ``--gradient-checkpointing --nvtx``;
2. ``grpo``: a few GRPO steps from that adapter that generate real rollouts with the configured engine;
3. ``eval``: one greedy eval generation of the SFT checkpoint on a few dev items per skill;
4. ``nsys``: a short Nsight Systems capture of two SFT steps (``profile_nsys.sh``) with an NVTX summary.

Checks: every command exits 0; SFT losses are finite; GRPO logged its steps and generated tokens;
GRPO rollouts and eval ran on the expected engine (vLLM when it is importable with CUDA and the engine
is ``auto`` or ``vllm``; a fallback to HF fails the smoke unless ``--allow-fallback``); the nsys
report and an NVTX ``fwd`` range exist (nsys missing fails unless ``--allow-no-nsys``).

Writes ``<results>/gpu_smoke.json`` and per-step logs under ``<work>/logs``. Exit 0 on pass, 1 on fail.
Outputs go to ``runs/showcase/gpu_smoke`` only; nothing in results/showcase/baselines is touched.

    PYTHONPATH=.:src python scripts/showcase/gpu_smoke.py
    PYTHONPATH=.:src python scripts/showcase/gpu_smoke.py --dry-run   # print the commands
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
S = "scripts/showcase"


def expected_engine(engine: str) -> str:
    from labpt.showcase.gen_engine import vllm_available

    return "vllm" if engine in ("auto", "vllm") and vllm_available() else ("legacy" if engine == "legacy" else "hf")


def read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    return [r for r in rows if r.get("type") != "run_meta"]


def nvtx_ranges(stats_dir: Path) -> list[str]:
    """Range names from the nsys ``nvtx_sum`` CSV written by profile_nsys.sh."""
    names: list[str] = []
    for path in stats_dir.glob("stats_nvtx_sum*.csv"):
        with path.open() as fh:
            for row in csv.DictReader(fh):
                name = row.get("Range") or row.get("Name") or ""
                names.append(name.lstrip(":"))
    return names


class Smoke:
    def __init__(self, cfg: dict[str, Any], args: argparse.Namespace) -> None:
        self.cfg, self.args = cfg, args
        self.work, self.res = Path(args.work), Path(args.results)
        self.logs = self.work / "logs"
        self.py = sys.executable
        self.engine = str(cfg.get("engine", "auto"))
        self.env = dict(os.environ, PYTHONPATH=f"{ROOT}:{ROOT / 'src'}")
        self.steps: dict[str, dict[str, Any]] = {}

    def sft_args(self, out: Path, steps: int) -> list[str]:
        c = self.cfg["sft"]
        cmd = [self.py, f"{S}/train_sft.py", "--model", self.cfg["model"], "--data", self.cfg["data"], "--skills", *self.cfg["skills"],
               "--out", str(out), "--n-per-skill", str(self.args.n_per_skill), "--steps", str(steps),
               "--batch-size", str(2 * int(c["micro_batch_size"])), "--micro-batch-size", str(c["micro_batch_size"]),
               "--max-length", str(c["max_length"]), "--seed", str(self.cfg.get("seed", 0)), "--nvtx", "--lr", str(c["lr_lora"])]
        if c.get("gradient_checkpointing"):
            cmd.append("--gradient-checkpointing")
        return cmd + ["--lora", "--lora-r", str(c["lora_r"]), "--lora-alpha", str(c["lora_alpha"])]

    def run(self, name: str, cmd: list[str], timeout: int) -> dict[str, Any]:
        log = self.logs / f"{name}.log"
        rec: dict[str, Any] = {"cmd": " ".join(cmd), "log": str(log)}
        print(f"+ [{name}] {' '.join(cmd)}", flush=True)
        if self.args.dry_run:
            rec.update(returncode=0, wall_s=0.0)
            return rec
        t0 = time.time()
        try:
            with log.open("w") as fh:
                rc = subprocess.run(cmd, cwd=ROOT, env=self.env, stdout=fh, stderr=subprocess.STDOUT, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            rc = -9
            rec["error"] = f"timeout after {timeout}s"
        rec.update(returncode=rc, wall_s=round(time.time() - t0, 1))
        if rc != 0:
            rec["log_tail"] = log.read_text(errors="replace").splitlines()[-25:] if log.exists() else []
        return rec

    def finish(self, name: str, rec: dict[str, Any], problems: list[str]) -> bool:
        if rec.get("returncode") not in (0, None):
            problems = [f"exit {rec['returncode']}", *problems]
        rec["problems"] = problems
        rec["status"] = "pass" if not problems else "fail"
        self.steps[name] = rec
        print(f"[gpu_smoke] {name}: {rec['status']} {problems or ''} ({rec.get('wall_s', 0)}s)", flush=True)
        return not problems

    # ------------------------------------------------------------------ steps
    def sft(self) -> bool:
        out = self.work / "sft"
        rec = self.run("sft", self.sft_args(out, self.args.sft_steps), timeout=1200)
        problems: list[str] = []
        if not self.args.dry_run and rec["returncode"] == 0:
            rows = read_rows(out / "steps.jsonl")
            losses = [r.get("loss") for r in rows]
            rec["losses"] = losses
            if len(rows) != self.args.sft_steps:
                problems.append(f"{len(rows)} SFT steps logged, expected {self.args.sft_steps}")
            if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in losses):
                problems.append(f"non-finite SFT loss {losses}")
            summ = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else {}
            rec["trainable_params"], rec["n_parameters"] = summ.get("trainable_params"), summ.get("n_parameters")
            if not summ or not (0 < (summ.get("trainable_params") or 0) < (summ.get("n_parameters") or 0)):
                problems.append("summary missing or LoRA did not freeze the base model")
            for p in (out / "hf" / "config.json", out / "adapter" / "adapter_config.json"):
                if not p.exists():
                    problems.append(f"missing {p}")
        return self.finish("sft", rec, problems)

    def grpo(self, want: str) -> bool:
        sft, out = self.work / "sft", self.work / "grpo"
        g = self.cfg["grpo"]
        cmd = [self.py, f"{S}/train_grpo.py", "--sft", str(sft / "hf"), "--data", self.cfg["data"], "--skills", *self.cfg["skills"],
               "--out", str(out), "--n-per-skill", str(self.args.n_per_skill), "--steps", str(self.args.grpo_steps),
               "--prompts-per-step", "2", "--group-size", "4", "--max-new-tokens", str(self.args.max_new_tokens),
               "--kl-coef", str(g["kl_coef"]), "--temperature", str(g["temperature"]), "--micro-batch-size", str(g["micro_batch_size"]),
               "--resample-rounds", "0", "--seed", str(self.cfg.get("seed", 0)), "--engine", self.engine, "--lr", str(g["lr_lora"]),
               "--lora", "--init-adapter", str(sft / "adapter")]
        for key, flag in (("vllm_gpu_mem", "--vllm-gpu-mem"), ("rollout_max_context", "--rollout-max-context"),
                          ("rollout_batch_tokens", "--rollout-batch-tokens")):
            if key in g:
                cmd += [flag, str(g[key])]
        if g.get("gradient_checkpointing"):
            cmd.append("--gradient-checkpointing")
        rec = self.run("grpo", cmd, timeout=1500)
        problems: list[str] = []
        if not self.args.dry_run and rec["returncode"] == 0:
            rows = read_rows(out / "steps.jsonl")
            summ = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else {}
            eng = summ.get("engine_status") or {}
            rec.update(steps_logged=len(rows), engine_used=eng.get("used"), engine_calls=eng.get("calls"),
                       fallbacks=eng.get("fallbacks"), response_len_mean=[r.get("response_len_mean") for r in rows],
                       rollout_s=[r.get("rollout_s") for r in rows], status_run=summ.get("status"))
            if len(rows) < self.args.grpo_steps:
                problems.append(f"{len(rows)} GRPO steps logged, expected {self.args.grpo_steps}")
            if not any((r.get("response_len_mean") or 0) > 0 for r in rows):
                problems.append("no generated tokens in the GRPO rollouts")
            problems += self.engine_problems("GRPO rollouts", eng, want)
        return self.finish("grpo", rec, problems)

    def eval(self, want: str) -> bool:
        out = self.work / "eval"
        cmd = [self.py, f"{S}/eval.py", "--model", str(self.work / "sft" / "hf"), "--tag", "smoke", "--data", self.cfg["data"],
               "--skills", *self.cfg["skills"], "--split", "dev", "--n", str(self.args.n_eval), "--out", str(out), "--engine", self.engine]
        rec = self.run("eval", cmd, timeout=1200)
        problems: list[str] = []
        if not self.args.dry_run and rec["returncode"] == 0:
            path = out / "smoke" / "summary_dev.json"
            summ = json.loads(path.read_text()) if path.exists() else {}
            rec["skills"] = {k: {"n_items": v.get("n_items"), "parse_rate": v.get("parse_rate"), "engine_used": v.get("engine_used")}
                             for k, v in summ.items()}
            missing = [s for s in self.cfg["skills"] if s not in summ]
            if missing:
                problems.append(f"no eval summary for {missing}")
            for s, v in summ.items():
                problems += self.engine_problems(f"eval {s}", v.get("engine") or {}, want)
        return self.finish("eval", rec, problems)

    def nsys(self) -> bool:
        out = self.work / "nsys"
        if shutil.which("nsys") is None and not self.args.dry_run:
            rec: dict[str, Any] = {"cmd": None, "nsys": None}
            if self.args.allow_no_nsys:
                rec.update(status="skipped", problems=[], note="nsys not installed; allowed by --allow-no-nsys")
                self.steps["nsys"] = rec
                print("[gpu_smoke] nsys: skipped (not installed)", flush=True)
                return True
            return self.finish("nsys", rec, ["nsys (Nsight Systems) is not installed"])
        cmd = ["bash", f"{S}/profile_nsys.sh", str(out), "--", *self.sft_args(self.work / "nsys_sft", 2)]
        rec = self.run("nsys", cmd, timeout=1200)
        problems: list[str] = []
        if not self.args.dry_run and rec["returncode"] == 0:
            ranges = nvtx_ranges(out)
            rec["nvtx_ranges"] = sorted(set(ranges))[:20]
            if not (out / "showcase.nsys-rep").exists():
                problems.append("no .nsys-rep report")
            if "fwd" not in ranges:
                problems.append("no NVTX fwd range in the nsys summary")
        return self.finish("nsys", rec, problems)

    def engine_problems(self, what: str, eng: dict[str, Any], want: str) -> list[str]:
        used = eng.get("used")
        if used is None:
            return [f"{what}: no engine recorded"]
        if used != want and not self.args.allow_fallback:
            reasons = [f.get("reason") for f in eng.get("fallbacks") or []]
            return [f"{what} ran on {used}, expected {want} (fallbacks: {reasons})"]
        return []


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/showcase/pilot.yaml")
    ap.add_argument("--work", default="runs/showcase/gpu_smoke")
    ap.add_argument("--results", default="results/showcase")
    ap.add_argument("--n-per-skill", type=int, default=4)
    ap.add_argument("--sft-steps", type=int, default=3)
    ap.add_argument("--grpo-steps", type=int, default=2)
    ap.add_argument("--n-eval", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--allow-fallback", action="store_true", help="pass even if vLLM fell back to HF generation")
    ap.add_argument("--allow-no-nsys", action="store_true", help="pass without Nsight Systems (the nsys step is skipped)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load((ROOT / args.config).read_text())
    smoke = Smoke(cfg, args)
    if not args.dry_run and smoke.work.exists():
        import shutil as _shutil
        _shutil.rmtree(smoke.work)
    smoke.logs.mkdir(parents=True, exist_ok=True)
    want = expected_engine(smoke.engine)
    t0 = time.time()
    ok = smoke.sft()
    if ok:  # GRPO and eval start from the SFT checkpoint
        ok = smoke.grpo(want) & smoke.eval(want)
    ok = smoke.nsys() & ok
    report = {"status": "pass" if ok else "fail", "expected_engine": want, "model": cfg["model"], "wall_s": round(time.time() - t0, 1),
              "steps": smoke.steps, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "dry_run": args.dry_run}
    if not args.dry_run:
        Path(args.results).mkdir(parents=True, exist_ok=True)
        (Path(args.results) / "gpu_smoke.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    steps = ", ".join(f"{k}={v['status']}" for k, v in smoke.steps.items())
    print(f"gpu smoke: {report['status']} in {report['wall_s']}s ({steps})", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
