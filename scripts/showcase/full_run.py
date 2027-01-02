"""Full run after a passing pilot (configs/showcase/full.yaml), one stage per call.

Only skills listed in ``passing_skills`` of the pilot gates (results/showcase/pilot/gates.json) are
trained, with the SFT mode (``lora`` or ``full``) chosen by the pilot. GRPO stages run only when the
pilot GRPO completed (``run_grpo_in_full``).

Stages (``--stage NAME``):

- ``full_sft``          SFT on all train_sft rows of the passing skills;
- ``full_sft_eval``     greedy eval on dev / test_id / test_ood;
- ``full_filter``       GRPO variance filter on train_grpo candidates;
- ``full_grpo_s<seed>`` GRPO with the true reward (LoRA: continues the SFT adapter);
- ``full_grpo_format``  the format-only reward control arm (shorter);
- ``full_grpo_eval``    eval of every finished GRPO run, plus paired comparisons against SFT;
- ``final_select``      per-skill choice of the final checkpoint by dev strict (never by test);
- ``export``            copies the final adapter (LoRA) or a bf16 checkpoint (full) to exports/;
- ``latency``           tokens/s and s/item for the base model and the final checkpoint;
- ``closed_loop``       scripts/showcase/demo_closed_loop.py, base vs final vs CPU policies;
- ``profile``           Nsight Systems (or torch profiler) on a few SFT and GRPO steps, then profile_summary.py.

    PYTHONPATH=.:src python scripts/showcase/full_run.py --stage full_sft
    PYTHONPATH=.:src python scripts/showcase/full_run.py --stage full_grpo_s0 --dry-run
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

import yaml

ROOT = Path(__file__).resolve().parents[2]
S = "scripts/showcase"
SPLITS = ("dev", "test_id", "test_ood")
NOT_APPLICABLE_EXIT = 0


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text()) if path.exists() else {}


class Full:
    def __init__(self, cfg: dict[str, Any], dry_run: bool = False) -> None:
        self.cfg, self.dry = cfg, dry_run
        self.py = sys.executable
        self.out, self.res = Path(cfg["out"]), Path(cfg["results"])
        self.engine = str(cfg.get("engine", "auto"))
        self.env = dict(os.environ, PYTHONPATH=f"{ROOT}:{ROOT / 'src'}")
        gates = _read(Path(cfg["pilot_gates"]))
        if not gates and dry_run:
            gates = {"passing_skills": ["protocol", "recovery", "design"], "sft_mode": "lora", "run_grpo_in_full": True}
        self.gates = gates
        self.skills: list[str] = list(gates.get("passing_skills", []))
        self.mode: str = gates.get("sft_mode", "lora")
        self.run_grpo = bool(gates.get("run_grpo_in_full"))

    def run(self, cmd: list[str]) -> int:
        print("+ " + " ".join(cmd), flush=True)
        return 0 if self.dry else subprocess.run(cmd, cwd=ROOT, env=self.env).returncode

    def run_all(self, cmds: list[list[str]]) -> int:
        for c in cmds:
            rc = self.run(c)
            if rc:
                return rc
        return 0

    def _guard(self) -> bool:
        if not self.skills:
            print("no passing skills in the pilot gates; nothing to do", flush=True)
            return False
        return True

    @property
    def sft_hf(self) -> str:
        return str(self.out / "sft" / "hf")

    def eval_cmds(self, ckpt: str, tag: str) -> list[list[str]]:
        n = self.cfg["eval"].get("n")
        return [[self.py, f"{S}/eval.py", "--model", ckpt, "--tag", tag, "--data", self.cfg["data"], "--skills", *self.skills,
                 "--split", split, "--out", str(self.res / "eval"), "--engine", self.engine] + (["--n", str(n)] if n else [])
                for split in self.cfg["eval"]["splits"]]

    def grpo_cmd(self, run: str, seed: int, steps: int, reward: str = "true", extra: list[str] | None = None) -> list[str]:
        g = self.cfg["grpo"]
        cmd = [self.py, f"{S}/train_grpo.py", "--sft", self.sft_hf, "--data", self.cfg["data"], "--skills", *self.skills,
               "--out", str(self.out / run), "--keep-ids", str(self.res / "grpo_filter" / "kept_ids.json"), "--reward", reward,
               "--steps", str(steps), "--prompts-per-step", str(g["prompts_per_step"]), "--group-size", str(g["group_size"]),
               "--kl-coef", str(g["kl_coef"]), "--temperature", str(g["temperature"]), "--micro-batch-size", str(g["micro_batch_size"]),
               "--resample-rounds", str(g["resample_rounds"]), "--seed", str(seed), "--engine", self.engine,
               "--lr", str(g["lr_lora"] if self.mode == "lora" else g["lr_full"])]
        if "vllm_gpu_mem" in g:
            cmd += ["--vllm-gpu-mem", str(g["vllm_gpu_mem"])]
        if "rollout_max_context" in g:
            cmd += ["--rollout-max-context", str(g["rollout_max_context"])]
        if "rollout_batch_tokens" in g:
            cmd += ["--rollout-batch-tokens", str(g["rollout_batch_tokens"])]
        if g.get("gradient_checkpointing"):
            cmd.append("--gradient-checkpointing")
        if self.mode == "lora":
            cmd += ["--lora", "--init-adapter", str(self.out / "sft" / "adapter")]
        return cmd + (extra or [])

    def grpo_runs(self) -> list[str]:
        return sorted(p.parent.name for p in self.out.glob("grpo*/summary.json") if (p.parent / "hf").exists())

    # ------------------------------------------------------------------ stages
    def full_sft(self) -> int:
        if not self._guard():
            return 0
        c = self.cfg["sft"]
        cmd = [self.py, f"{S}/train_sft.py", "--model", self.cfg["model"], "--data", self.cfg["data"], "--skills", *self.skills,
               "--out", str(self.out / "sft"), "--steps", str(c["steps"]), "--batch-size", str(c["batch_size"]),
               "--micro-batch-size", str(c["micro_batch_size"]), "--max-length", str(c["max_length"]),
               "--seed", str(self.cfg.get("seed", 0)), "--nvtx", "--lr", str(c["lr_lora"] if self.mode == "lora" else c["lr_full"]),
               "--warmup-ratio", str(c.get("warmup_ratio", 0.05)),
               "--lr-schedule", str(c.get("lr_schedule", "cosine")),
               "--max-grad-norm", str(c.get("max_grad_norm", 1.0))]
        if c.get("n_per_skill"):
            cmd += ["--n-per-skill", str(c["n_per_skill"])]
        if c.get("gradient_checkpointing"):
            cmd.append("--gradient-checkpointing")
        if self.mode == "lora":
            cmd += ["--lora", "--lora-r", str(c["lora_r"]), "--lora-alpha", str(c["lora_alpha"])]
        return self.run(cmd)

    def full_sft_eval(self) -> int:
        return self.run_all(self.eval_cmds(self.sft_hf, "sft")) if self._guard() else 0

    def full_filter(self) -> int:
        if not (self._guard() and self.run_grpo):
            print("full_filter: GRPO not run in the full stage (pilot GRPO did not complete)", flush=True)
            return 0
        f = self.cfg["grpo_filter"]
        return self.run([self.py, f"{S}/filter_grpo_prompts.py", "--model", self.sft_hf, "--data", self.cfg["data"], "--skills", *self.skills,
                         "--n", str(f["n_per_skill"]), "--group-size", str(f["group_size"]), "--temperature", str(f["temperature"]),
                         "--engine", self.engine, "--out", str(self.res / "grpo_filter")])

    def full_grpo(self, seed: int) -> int:
        if not (self._guard() and self.run_grpo):
            return 0
        rc = self.run(self.grpo_cmd(f"grpo_s{seed}", seed, int(self.cfg["grpo"]["steps"])))
        return 0 if rc == 3 else rc  # zero-variance abort keeps the run's summary and checkpoint

    def full_grpo_format(self) -> int:
        if not (self._guard() and self.run_grpo):
            return 0
        rc = self.run(self.grpo_cmd("grpo_format_s0", 0, int(self.cfg["format_control"]["steps"]), reward="format"))
        return 0 if rc == 3 else rc

    def full_grpo_eval(self) -> int:
        if not self._guard():
            return 0
        cmds: list[list[str]] = []
        for run in self.grpo_runs():
            cmds += self.eval_cmds(str(self.out / run / "hf"), run)
            for split in self.cfg["eval"]["splits"]:
                for skill in self.skills:
                    a, b = self.res / "eval" / run / skill / f"{split}.jsonl", self.res / "eval" / "sft" / skill / f"{split}.jsonl"
                    cmds.append([self.py, f"{S}/eval.py", "--compare", str(a), str(b), "--data", self.cfg["data"], "--out", str(self.res / "eval")])
        return self.run_all(cmds)

    def final_select(self) -> int:
        """Per skill, the GRPO true-reward run with the best dev strict if it is not below SFT; else SFT (dev only)."""
        if not self._guard() or self.dry:
            return 0
        sft = _read(self.res / "eval" / "sft" / "summary_dev.json")
        cands = {r: _read(self.res / "eval" / r / "summary_dev.json") for r in self.grpo_runs() if not r.startswith("grpo_format")}
        per_skill, votes = {}, {}
        for skill in self.skills:
            best, best_s = "sft", sft.get(skill, {}).get("strict", -1.0)
            for run, summ in cands.items():
                s = summ.get(skill, {}).get("strict")
                if s is not None and s >= best_s:
                    best, best_s = run, s
            per_skill[skill] = {"choice": best, "dev_strict": best_s, "sft_dev_strict": sft.get(skill, {}).get("strict")}
            votes[best] = votes.get(best, 0) + 1
        # One multi-skill checkpoint is shipped: the run chosen for most skills (ties prefer GRPO over SFT).
        final = max(votes, key=lambda r: (votes[r], r != "sft"))
        report = {"final_run": final, "per_skill": per_skill, "sft_mode": self.mode, "rule": "dev strict; GRPO kept only if >= SFT"}
        (self.res / "final_selection.json").write_text(json.dumps(report, indent=1) + "\n")
        print(f"final checkpoint: {final} {per_skill}", flush=True)
        return 0

    def _final(self) -> tuple[str, Path]:
        sel = _read(self.res / "final_selection.json")
        run = sel.get("final_run", "sft")
        return run, self.out / run

    def export(self) -> int:
        if not self._guard() or self.dry:
            return 0
        run, d = self._final()
        dst = ROOT / "exports" / f"showcase_{run}"
        if dst.exists():
            shutil.rmtree(dst)
        if self.mode == "lora" and (d / "adapter").exists():
            shutil.copytree(d / "adapter", dst)
            kind = "lora_adapter"
        else:
            rc = self.run([self.py, f"{S}/export_checkpoint.py", "--src", str(d / "hf"), "--out", str(dst), "--dtype", "bfloat16"])
            if rc:
                return rc
            kind = "full_bf16"
        size = sum(p.stat().st_size for p in dst.rglob("*") if p.is_file())
        meta = {"run": run, "kind": kind, "base_model": self.cfg["model"], "skills": self.skills, "bytes": size, "source": str(d)}
        (dst / "showcase_export.json").write_text(json.dumps(meta, indent=1) + "\n")
        print(f"exported {kind} ({size / 1e6:.1f} MB) -> {dst}", flush=True)
        return 0

    def latency(self) -> int:
        if not self._guard():
            return 0
        run, d = self._final() if not self.dry else ("sft", self.out / "sft")
        n = str(self.cfg["latency"]["n"])
        return self.run_all([[self.py, f"{S}/run_baselines.py", "--model", m, "--latency", "--n", n, "--skills", *self.skills, "--tag", tag,
                              "--engine", self.engine, "--out", str(self.res)]
                             for m, tag in ((self.cfg["model"], "base"), (str(d / "hf"), run))])

    def closed_loop(self) -> int:
        run, d = self._final() if not self.dry else ("sft", self.out / "sft")
        c = self.cfg["closed_loop"]
        return self.run([self.py, f"{S}/demo_closed_loop.py", "--data", self.cfg["data"], "--split", c["split"],
                         "--n-scenarios", str(c["n_scenarios"]), "--base-model", self.cfg["model"], "--trained-model", str(d / "hf"),
                         "--engine", self.engine, "--out", str(self.res / "demo_closed_loop")])

    def profile(self) -> int:
        """Short Nsight Systems captures (NVTX ranges) of SFT and GRPO steps; torch profiler traces; summary."""
        if not self._guard():
            return 0
        p, c = self.cfg["profile"], self.cfg["sft"]
        prof = ROOT / "results" / "showcase" / "profile"
        sft = [self.py, f"{S}/train_sft.py", "--model", self.cfg["model"], "--data", self.cfg["data"], "--skills", *self.skills,
               "--out", "runs/showcase/profile_sft", "--steps", str(p["sft_steps"]), "--batch-size", str(c["batch_size"]),
               "--micro-batch-size", str(c["micro_batch_size"]), "--max-length", str(c["max_length"]), "--n-per-skill", "64",
               "--nvtx", "--gradient-checkpointing", "--lr", str(c["lr_lora"] if self.mode == "lora" else c["lr_full"])]
        if self.mode == "lora":
            sft += ["--lora", "--lora-r", str(c["lora_r"]), "--lora-alpha", str(c["lora_alpha"])]
        grpo = self.grpo_cmd("profile_grpo_tmp", 0, int(p["grpo_steps"]))
        grpo[grpo.index("--out") + 1] = "runs/showcase/profile_grpo"
        grpo[grpo.index("--prompts-per-step") + 1] = str(p["grpo_prompts_per_step"])
        if not (self.res / "grpo_filter" / "kept_ids.json").exists():
            i = grpo.index("--keep-ids")
            del grpo[i:i + 2]
        # The HF rollout engine keeps the capture in one process, so every NVTX range lands in one timeline.
        grpo[grpo.index("--engine") + 1] = "hf"
        rc = self.run(["bash", f"{S}/profile_nsys.sh", str(prof / "nsys_sft"), "--", *sft])
        rc = rc or self.run(["bash", f"{S}/profile_nsys.sh", str(prof / "nsys_grpo"), "--", *grpo])
        # Torch profiler traces in separate short runs (Kineto and nsys both use CUPTI,
        # and torch.autograd.profiler.emit_nvtx conflicts with Kineto trace export).
        tsft = [a for a in sft if a != "--nvtx"] + ["--profile"]
        tsft[tsft.index("--out") + 1] = "runs/showcase/profile_sft_torch"
        tgrpo = [a for a in grpo if a != "--nvtx"] + ["--profile"]
        tgrpo[tgrpo.index("--out") + 1] = "runs/showcase/profile_grpo_torch"
        rc = rc or self.run(tsft) or self.run(tgrpo)
        if not self.dry:
            for name in ("sft", "grpo"):
                src = ROOT / "runs" / "showcase" / f"profile_{name}_torch" / "profile"
                if src.exists():
                    shutil.copytree(src, prof / f"torch_{name}", dirs_exist_ok=True)
        return rc or self.run([self.py, f"{S}/profile_summary.py", "--out", str(prof)])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/showcase/full.yaml")
    ap.add_argument("--stage", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    f = Full(yaml.safe_load(Path(args.config).read_text()), dry_run=args.dry_run)
    t0 = time.time()
    if args.stage.startswith("full_grpo_s") and args.stage[len("full_grpo_s"):].isdigit():
        rc = f.full_grpo(int(args.stage[len("full_grpo_s"):]))
    elif args.stage in ("full_sft", "full_sft_eval", "full_filter", "full_grpo_format", "full_grpo_eval", "final_select", "export",
                        "latency", "closed_loop", "profile"):
        rc = getattr(f, args.stage)()
    else:
        ap.error(f"unknown stage {args.stage!r}")
    print(f"[full] {args.stage}: exit {rc} ({time.time() - t0:.0f}s)", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
