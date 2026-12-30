"""Cheap pilot with explicit go/no-go gates (configs/showcase/pilot.yaml).

Stages and gates (per skill, on dev):
1. base few-shot eval of ``model``                      -> reference strict rate
2. small SFT, then eval of the SFT checkpoint           -> gate: strict >= base + 0.15 and parse rate >= 0.95
3. GRPO prompt filter from the SFT checkpoint           -> gate: kept fraction >= 0.33 and zero-variance <= 0.50
4. short GRPO (true reward), then eval                  -> gate: dev strict not below SFT, train reward mean up
Abort rules: the first failed gate stops the pilot (``--continue-on-fail`` overrides);
GRPO itself aborts when the zero-variance fraction exceeds 0.30 for 20 consecutive steps.

Writes <results>/pilot_report.json. ``--dry-run`` prints the commands without running them.

    PYTHONPATH=.:src python scripts/showcase/pilot.py --config configs/showcase/pilot.yaml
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


def commands(cfg: dict[str, Any]) -> dict[str, list[str]]:
    py = sys.executable
    sk, data, out, res = cfg["skills"], cfg["data"], cfg["out"], cfg["results"]
    b, sft, flt, g = cfg["base_eval"], cfg["sft"], cfg["grpo_filter"], cfg["grpo"]
    seed = str(cfg.get("seed", 0))
    base_tag = "base_fs" + str(b["few_shot"])
    cmds = {
        "base_eval": [py, f"{S}/eval.py", "--model", cfg["model"], "--tag", base_tag, "--data", data, "--skills", *sk, "--split", "dev",
                      "--n", str(b["n_dev"]), "--few-shot", str(b["few_shot"]), "--few-shot-mode", b["few_shot_mode"],
                      "--batch-size", str(b["batch_size"]), "--out", f"{res}/eval"],
        "sft": [py, f"{S}/train_sft.py", "--model", cfg["model"], "--data", data, "--skills", *sk, "--out", f"{out}/sft",
                "--n-per-skill", str(sft["n_per_skill"]), "--steps", str(sft["steps"]), "--batch-size", str(sft["batch_size"]),
                "--micro-batch-size", str(sft["micro_batch_size"]), "--lr", str(sft["lr"]), "--max-length", str(sft["max_length"]),
                "--seed", seed] + (["--gradient-checkpointing"] if sft.get("gradient_checkpointing") else []),
        "sft_eval": [py, f"{S}/eval.py", "--model", f"{out}/sft/hf", "--tag", "sft", "--data", data, "--skills", *sk, "--split", "dev",
                     "--n", str(b["n_dev"]), "--batch-size", str(b["batch_size"]), "--out", f"{res}/eval"],
        "grpo_filter": [py, f"{S}/filter_grpo_prompts.py", "--model", f"{out}/sft/hf", "--data", data, "--skills", *sk,
                        "--n", str(flt["n_per_skill"]), "--group-size", str(flt["group_size"]), "--temperature", str(flt["temperature"]),
                        "--batch-size", str(flt["batch_size"]), "--out", f"{res}/grpo_filter"],
        "grpo": [py, f"{S}/train_grpo.py", "--sft", f"{out}/sft/hf", "--data", data, "--skills", *sk, "--out", f"{out}/grpo",
                 "--keep-ids", f"{res}/grpo_filter/kept_ids.json", "--steps", str(g["steps"]), "--prompts-per-step", str(g["prompts_per_step"]),
                 "--group-size", str(g["group_size"]), "--lr", str(g["lr"]), "--kl-coef", str(g["kl_coef"]), "--temperature", str(g["temperature"]),
                 "--micro-batch-size", str(g["micro_batch_size"]), "--resample-rounds", str(g["resample_rounds"]), "--batched-group", "--seed", seed],
        "grpo_eval": [py, f"{S}/eval.py", "--model", f"{out}/grpo/hf", "--tag", "grpo", "--data", data, "--skills", *sk, "--split", "dev",
                      "--n", str(b["n_dev"]), "--batch-size", str(b["batch_size"]), "--out", f"{res}/eval"],
    }
    return cmds


def _summary(res: str, tag: str) -> dict[str, Any]:
    p = Path(res) / "eval" / tag / "summary_dev.json"
    return json.loads(p.read_text()) if p.exists() else {}


def gate_sft(cfg: dict[str, Any], base_tag: str) -> dict[str, Any]:
    base, sft, g = _summary(cfg["results"], base_tag), _summary(cfg["results"], "sft"), cfg["gates"]
    out = {}
    for skill in cfg["skills"]:
        b, s = base.get(skill, {}), sft.get(skill, {})
        ok = bool(b and s) and s["strict"] >= b["strict"] + g["sft_strict_margin_over_base"] and s["parse_rate"] >= g["sft_parse_rate_min"]
        out[skill] = {"pass": ok, "base_strict": b.get("strict"), "sft_strict": s.get("strict"), "sft_parse_rate": s.get("parse_rate")}
    return out


def gate_filter(cfg: dict[str, Any]) -> dict[str, Any]:
    g, out = cfg["gates"], {}
    for skill in cfg["skills"]:
        p = Path(cfg["results"]) / "grpo_filter" / f"{skill}.json"
        st = json.loads(p.read_text()) if p.exists() else {}
        ok = bool(st) and st["kept_fraction"] >= g["filter_kept_min"] and st["zero_variance_fraction"] <= g["filter_zero_variance_max"]
        out[skill] = {"pass": ok, "kept_fraction": st.get("kept_fraction"), "zero_variance_fraction": st.get("zero_variance_fraction")}
    return out


def gate_grpo(cfg: dict[str, Any]) -> dict[str, Any]:
    sft, grpo = _summary(cfg["results"], "sft"), _summary(cfg["results"], "grpo")
    steps_path = Path(cfg["out"]) / "grpo" / "steps.jsonl"
    rows = [json.loads(line) for line in steps_path.read_text().splitlines()] if steps_path.exists() else []
    rewards = [r["reward_mean"] for r in rows if r.get("type") != "run_meta" and r.get("reward_mean") is not None]
    q = max(1, len(rewards) // 4)
    first, last = (sum(rewards[:q]) / q, sum(rewards[-q:]) / q) if rewards else (None, None)
    out: dict[str, Any] = {"train_reward_first_quarter": first, "train_reward_last_quarter": last,
                           "reward_mean_up": bool(rewards) and last > first}
    for skill in cfg["skills"]:
        s, g = sft.get(skill, {}), grpo.get(skill, {})
        ok = bool(s and g) and g["strict"] >= s["strict"]
        out[skill] = {"pass": ok and out["reward_mean_up"], "sft_strict": s.get("strict"), "grpo_strict": g.get("strict"),
                      "sft_mean": s.get("mean_reward"), "grpo_mean": g.get("mean_reward")}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/showcase/pilot.yaml")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--continue-on-fail", action="store_true")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    cmds = commands(cfg)
    base_tag = "base_fs" + str(cfg["base_eval"]["few_shot"])
    if args.dry_run:
        for name, c in cmds.items():
            print(f"[{name}] " + " ".join(c))
        return 0
    res = Path(cfg["results"])
    res.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"config": cfg, "stages": {}, "gates": {}}
    env = dict(os.environ, PYTHONPATH=f"{ROOT}:{ROOT / 'src'}")

    def stage(name: str) -> bool:
        t0 = time.time()
        rc = subprocess.run(cmds[name], cwd=ROOT, env=env).returncode
        report["stages"][name] = {"returncode": rc, "wall_s": round(time.time() - t0, 1)}
        (res / "pilot_report.json").write_text(json.dumps(report, indent=1, default=str))
        return rc == 0

    plan = [("base_eval", None), ("sft", None), ("sft_eval", ("sft", lambda: gate_sft(cfg, base_tag))),
            ("grpo_filter", ("filter", lambda: gate_filter(cfg))), ("grpo", None), ("grpo_eval", ("grpo", lambda: gate_grpo(cfg)))]
    status = "go"
    for name, gate in plan:
        if not stage(name):
            status = f"abort: stage {name} failed (exit {report['stages'][name]['returncode']})"
            break
        if gate:
            gname, fn = gate
            result = fn()
            report["gates"][gname] = result
            ok = all(v["pass"] for k, v in result.items() if isinstance(v, dict))
            print(f"gate {gname}: {'pass' if ok else 'FAIL'} {json.dumps(result, default=str)}", flush=True)
            if not ok:
                status = f"no-go: gate {gname} failed"
                if not args.continue_on_fail:
                    break
    report["status"] = status
    (res / "pilot_report.json").write_text(json.dumps(report, indent=1, default=str))
    print(f"pilot: {status}", flush=True)
    return 0 if status == "go" else 1


if __name__ == "__main__":
    sys.exit(main())
