"""Pilot with per-skill go/no-go gates (configs/showcase/pilot.yaml).

Stages (``--stage NAME``; ``--stage all`` runs them in order; run_lambda.sh wraps each in a
results/showcase/stages/<stage>.done / .failed marker):

- ``base_baselines``: base model on the first ``n_dev`` dev items, 0- and 3-shot greedy, plus k samples (3-shot);
- ``large_baselines`` / ``large_baselines_optional``: larger models, greedy, on a smaller dev subset;
- ``pilot_sft``: short SFT (LoRA by default) on all configured skills;
- ``pilot_sft_eval``: zero-shot greedy eval of the pilot SFT on the same dev items; writes ``sft_gate.json``;
- ``pilot_sft_full``: only when LoRA misses the SFT gate on some skill: the same pilot with full fine-tuning;
  the mode with more passing skills is kept (ties keep LoRA) in ``sft_choice.json``;
- ``pilot_variance``: GRPO variance-filter check on a small train_grpo sample for SFT-passing skills;
- ``pilot_grpo``: a few GRPO steps on skills passing both gates (throughput and stability, not a quality gate);
- ``pilot_gates``: writes ``gates.json`` (per-skill pass, passing skills, SFT mode, GRPO pilot status);
  exits 3 on a no-go (no skill passes).

Gates per skill: pilot SFT strict >= best base few-shot strict + 0.15 and parse rate >= 0.95 (dev);
at most half of the GRPO groups have zero reward variance.

    PYTHONPATH=.:src python scripts/showcase/pilot.py --config configs/showcase/pilot.yaml --stage all
    PYTHONPATH=.:src python scripts/showcase/pilot.py --stage pilot_sft --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
S = "scripts/showcase"
STAGES = ("base_baselines", "large_baselines", "large_baselines_optional", "pilot_sft", "pilot_sft_eval", "pilot_sft_full",
          "pilot_variance", "pilot_grpo", "pilot_gates")
NO_GO_EXIT = 3


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text()) if path.exists() else {}


def _write(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=str) + "\n")


class Pilot:
    def __init__(self, cfg: dict[str, Any], dry_run: bool = False) -> None:
        self.cfg, self.dry = cfg, dry_run
        self.py = sys.executable
        self.res, self.out = Path(cfg["results"]), Path(cfg["out"])
        self.engine = str(cfg.get("engine", "auto"))
        self.env = dict(os.environ, PYTHONPATH=f"{ROOT}:{ROOT / 'src'}")

    # ------------------------------------------------------------------ helpers
    def run(self, cmd: list[str]) -> int:
        print("+ " + " ".join(cmd), flush=True)
        if self.dry:
            return 0
        return subprocess.run(cmd, cwd=ROOT, env=self.env).returncode

    def run_all(self, cmds: list[list[str]]) -> int:
        for c in cmds:
            rc = self.run(c)
            if rc:
                return rc
        return 0

    def sft_dir(self, mode: str) -> Path:
        return self.out / ("sft" if mode == "lora" else "sft_full")

    def choice(self) -> dict[str, Any]:
        c = _read(self.res / "sft_choice.json")
        mode = c.get("mode", self.cfg["sft"]["mode"])
        return {"mode": mode, "dir": str(self.sft_dir(mode)), **c}

    def base_strict(self, skill: str) -> tuple[str | None, float | None]:
        """Best base-model few-shot greedy-or-sampled strict rate on dev from baselines_summary.json."""
        summ = _read(Path(self.cfg["baseline_results"]) / "baselines_summary.json")
        arms = summ.get(skill, {}).get("dev", {})
        cands = [(a, s["strict"]) for a, s in arms.items()
                 if s.get("model") == self.cfg["model"] and (s.get("few_shot") or 0) > 0 and s.get("n_items") == self.cfg["base_eval"]["n_dev"]]
        return max(cands, key=lambda t: t[1]) if cands else (None, None)

    def sft_gate(self, tag: str) -> dict[str, Any]:
        g = self.cfg["gates"]
        summ = _read(self.res / "eval" / tag / "summary_dev.json")
        out: dict[str, Any] = {}
        for skill in self.cfg["skills"]:
            arm, b = self.base_strict(skill)
            s = summ.get(skill, {})
            ok = b is not None and bool(s) and s["strict"] >= b + g["sft_strict_margin_over_base"] and s["parse_rate"] >= g["sft_parse_rate_min"]
            out[skill] = {"pass": bool(ok), "base_arm": arm, "base_fewshot_strict": b, "sft_strict": s.get("strict"),
                          "sft_parse_rate": s.get("parse_rate"), "sft_mean": s.get("mean_reward"),
                          "rule": f"strict >= base + {g['sft_strict_margin_over_base']} and parse >= {g['sft_parse_rate_min']}"}
        return out

    def sft_cmd(self, mode: str) -> list[str]:
        c = self.cfg["sft"]
        cmd = [self.py, f"{S}/train_sft.py", "--model", self.cfg["model"], "--data", self.cfg["data"], "--skills", *self.cfg["skills"],
               "--out", str(self.sft_dir(mode)), "--n-per-skill", str(c["n_per_skill"]), "--steps", str(c["steps"]),
               "--batch-size", str(c["batch_size"]), "--micro-batch-size", str(c["micro_batch_size"]),
               "--max-length", str(c["max_length"]), "--seed", str(self.cfg.get("seed", 0)), "--nvtx",
               "--lr", str(c["lr_lora"] if mode == "lora" else c["lr_full"]),
               "--warmup-ratio", str(c.get("warmup_ratio", 0.05)),
               "--lr-schedule", str(c.get("lr_schedule", "cosine")),
               "--max-grad-norm", str(c.get("max_grad_norm", 1.0))]
        if c.get("gradient_checkpointing"):
            cmd.append("--gradient-checkpointing")
        if mode == "lora":
            cmd += ["--lora", "--lora-r", str(c["lora_r"]), "--lora-alpha", str(c["lora_alpha"])]
        return cmd

    def eval_cmd(self, ckpt: str, tag: str, skills: list[str]) -> list[str]:
        return [self.py, f"{S}/eval.py", "--model", ckpt, "--tag", tag, "--data", self.cfg["data"], "--skills", *skills,
                "--split", "dev", "--n", str(self.cfg["sft_eval"]["n_dev"]), "--out", str(self.res / "eval"), "--engine", self.engine]

    # ------------------------------------------------------------------ stages
    def base_baselines(self) -> int:
        b = self.cfg["base_eval"]
        cmds = []
        for fs in b["few_shot"]:
            cmd = [self.py, f"{S}/run_baselines.py", "--model", self.cfg["model"], "--tag", "base", "--data", self.cfg["data"],
                   "--skills", *self.cfg["skills"], "--splits", "dev", "--n", str(b["n_dev"]), "--few-shot", str(fs),
                   "--few-shot-mode", b["few_shot_mode"], "--engine", self.engine, "--max-context", str(b["max_context"]),
                   "--out", self.cfg["baseline_results"]]
            if fs > 0 and b.get("k"):
                cmd += ["--k", str(b["k"]), "--temperature", str(b["temperature"])]
            cmds.append(cmd)
        return self.run_all(cmds)

    def _large(self, models: list[str]) -> int:
        lb = self.cfg["larger_baselines"]
        cmds = [[self.py, f"{S}/run_baselines.py", "--model", m, "--data", self.cfg["data"], "--skills", *self.cfg["skills"],
                 "--splits", "dev", "--n", str(lb["n_dev"]), "--few-shot", str(fs), "--engine", self.engine,
                 "--max-context", str(lb["max_context"]), "--out", self.cfg["baseline_results"]]
                for m in models for fs in lb["few_shot"]]
        return self.run_all(cmds)

    def large_baselines(self) -> int:
        return self._large(self.cfg["larger_baselines"]["models"])

    def large_baselines_optional(self) -> int:
        return self._large(self.cfg["larger_baselines"].get("optional_models", []))

    def pilot_sft(self) -> int:
        return self.run(self.sft_cmd(self.cfg["sft"]["mode"]))

    def pilot_sft_eval(self) -> int:
        mode = self.cfg["sft"]["mode"]
        rc = self.run(self.eval_cmd(str(self.sft_dir(mode) / "hf"), f"sft_{mode}", self.cfg["skills"]))
        if rc or self.dry:
            return rc
        gate = self.sft_gate(f"sft_{mode}")
        _write(self.res / "sft_gate.json", {"mode": mode, "skills": gate})
        _write(self.res / "sft_choice.json", {"mode": mode, "gate": gate})
        print(f"SFT gate ({mode}): " + ", ".join(f"{k}={'pass' if v['pass'] else 'FAIL'}" for k, v in gate.items()), flush=True)
        return 0

    def pilot_sft_full(self) -> int:
        """Full fine-tuning fallback, only when the LoRA pilot misses the SFT gate on some skill."""
        first = _read(self.res / "sft_gate.json")
        if self.cfg["sft"]["mode"] == "lora" and not self.cfg["sft"].get("full_fallback", True):
            gate = first.get("skills", {})
            if not self.dry:
                _write(self.res / "sft_choice.json", {"mode": "lora", "gate": gate,
                       "lora_passing": sum(v["pass"] for v in gate.values()), "full_fallback": "disabled"})
            print("pilot_sft_full: disabled in config; keeping the LoRA checkpoint", flush=True)
            return 0
        if self.cfg["sft"]["mode"] != "lora" or (first and all(v["pass"] for v in first["skills"].values())):
            print("pilot_sft_full: not needed", flush=True)
            return 0
        rc = self.run(self.sft_cmd("full")) or self.run(self.eval_cmd(str(self.sft_dir("full") / "hf"), "sft_full", self.cfg["skills"]))
        if rc or self.dry:
            return rc
        full = self.sft_gate("sft_full")
        n_lora = sum(v["pass"] for v in first.get("skills", {}).values())
        n_full = sum(v["pass"] for v in full.values())
        mode, gate = ("full", full) if n_full > n_lora else ("lora", first.get("skills", {}))
        _write(self.res / "sft_choice.json", {"mode": mode, "gate": gate, "lora_passing": n_lora, "full_passing": n_full})
        print(f"SFT mode: {mode} (LoRA passes {n_lora}, full passes {n_full})", flush=True)
        return 0

    def _sft_passing(self) -> list[str]:
        gate = self.choice().get("gate", {})
        return [s for s in self.cfg["skills"] if gate.get(s, {}).get("pass")]

    def pilot_variance(self) -> int:
        skills = self._sft_passing() if not self.dry else self.cfg["skills"]
        if not skills:
            print("pilot_variance: no skill passed the SFT gate", flush=True)
            return 0
        v, ch = self.cfg["variance_check"], self.choice()
        return self.run([self.py, f"{S}/filter_grpo_prompts.py", "--model", f"{ch['dir']}/hf", "--data", self.cfg["data"],
                         "--skills", *skills, "--n", str(v["n_per_skill"]), "--group-size", str(v["group_size"]),
                         "--temperature", str(v["temperature"]), "--engine", self.engine, "--out", str(self.res / "variance")])

    def variance_gate(self) -> dict[str, Any]:
        g, out = self.cfg["gates"], {}
        for skill in self.cfg["skills"]:
            st = _read(self.res / "variance" / f"{skill}.json")
            ok = bool(st) and st["zero_variance_fraction"] <= g["variance_zero_frac_max"]
            out[skill] = {"pass": bool(ok), "zero_variance_fraction": st.get("zero_variance_fraction"),
                          "kept_fraction": st.get("kept_fraction"), "mean_reward": st.get("mean_reward"),
                          "rule": f"zero-variance fraction <= {g['variance_zero_frac_max']}"}
        return out

    def pilot_grpo(self) -> int:
        vg = self.variance_gate()
        skills = [s for s in self._sft_passing() if vg[s]["pass"]] if not self.dry else self.cfg["skills"]
        if not skills:
            print("pilot_grpo: no skill passed both gates", flush=True)
            return 0
        g, ch = self.cfg["grpo"], self.choice()
        cmd = [self.py, f"{S}/train_grpo.py", "--sft", f"{ch['dir']}/hf", "--data", self.cfg["data"], "--skills", *skills,
               "--out", str(self.out / "grpo"), "--keep-ids", str(self.res / "variance" / "kept_ids.json"),
               "--steps", str(g["steps"]), "--prompts-per-step", str(g["prompts_per_step"]), "--group-size", str(g["group_size"]),
               "--kl-coef", str(g["kl_coef"]), "--temperature", str(g["temperature"]), "--micro-batch-size", str(g["micro_batch_size"]),
               "--resample-rounds", str(g["resample_rounds"]), "--seed", str(self.cfg.get("seed", 0)), "--engine", self.engine,
               "--lr", str(g["lr_lora"] if ch["mode"] == "lora" else g["lr_full"])]
        if "vllm_gpu_mem" in g:
            cmd += ["--vllm-gpu-mem", str(g["vllm_gpu_mem"])]
        if "rollout_max_context" in g:
            cmd += ["--rollout-max-context", str(g["rollout_max_context"])]
        if "rollout_batch_tokens" in g:
            cmd += ["--rollout-batch-tokens", str(g["rollout_batch_tokens"])]
        if g.get("gradient_checkpointing"):
            cmd.append("--gradient-checkpointing")
        if ch["mode"] == "lora":
            cmd += ["--lora", "--init-adapter", f"{ch['dir']}/adapter"]
        rc = self.run(cmd)
        if rc == 3:  # zero-variance abort: recorded by pilot_gates, not a crash
            return 0
        return rc

    def pilot_gates(self) -> int:
        if self.dry:
            print("pilot_gates: would write gates.json from sft_choice.json, variance/*.json, and grpo/summary.json", flush=True)
            return 0
        ch = self.choice()
        sg, vg = ch.get("gate", {}), self.variance_gate()
        summ = _read(self.out / "grpo" / "summary.json")
        steps = [json.loads(x) for x in (self.out / "grpo" / "steps.jsonl").read_text().splitlines()] if (self.out / "grpo" / "steps.jsonl").exists() else []
        steps = [s for s in steps if s.get("type") != "run_meta"]

        def mean(key: str) -> float | None:
            vals = [s[key] for s in steps if isinstance(s.get(key), (int, float))]
            return sum(vals) / len(vals) if vals else None

        grpo = {"status": summ.get("status", "not run"), "steps": len(steps), "reward_mean_first": summ.get("reward_mean_first"),
                "reward_mean_last": summ.get("reward_mean_last"), "rollout_s_mean": mean("rollout_s"), "train_s_mean": mean("train_s"),
                "tokens_per_s_mean": mean("tokens_per_s"), "gpu_mem_peak_gb_max": max((s.get("gpu_mem_peak_gb") or 0) for s in steps) if steps else None,
                "engine": summ.get("engine_status")}
        grpo["ok"] = grpo["status"] == "completed"
        skills = {}
        for s in self.cfg["skills"]:
            a, b = sg.get(s, {"pass": False}), vg[s]
            skills[s] = {"pass": bool(a.get("pass") and b["pass"]), "sft_gate": a, "variance_gate": b}
        passing = [s for s, v in skills.items() if v["pass"]]
        report = {"sft_mode": ch["mode"], "sft_dir": ch["dir"], "skills": skills, "passing_skills": passing,
                  "grpo_pilot": grpo, "run_grpo_in_full": bool(passing) and grpo["ok"], "go": bool(passing),
                  "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        _write(self.res / "gates.json", report)
        print(f"pilot gates: go={report['go']} passing={passing} sft_mode={ch['mode']} grpo_pilot={grpo['status']}", flush=True)
        return 0 if report["go"] else NO_GO_EXIT


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/showcase/pilot.yaml")
    ap.add_argument("--stage", default="all", choices=("all", *STAGES))
    ap.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    p = Pilot(cfg, dry_run=args.dry_run)
    for name in STAGES if args.stage == "all" else (args.stage,):
        if args.stage == "all" and name == "large_baselines_optional":
            continue
        t0 = time.time()
        rc = getattr(p, name)()
        print(f"[pilot] {name}: exit {rc} ({time.time() - t0:.0f}s)", flush=True)
        if rc:
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
