"""Summarize S2-hard experiment 1 over seeds.

Pass criteria: SFT exact step rate in [0.45, 0.65]; mean(full) - mean(format-only) >= +0.05 with
2 sigma <= 0.04, where 2 sigma = 2 * sqrt(sd_full^2 / n + sd_format^2 / n) over seeds.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
from pathlib import Path


def ms(xs):
    if not xs:
        return None, None
    return st.mean(xs), (st.stdev(xs) if len(xs) > 1 else 0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    root = Path(args.results) / "s2_hard"
    seeds = [int(s) for s in args.seeds.split(",")]
    rep: dict = {"per_seed": {}}
    vals: dict = {"sft": [], "grpo_true": [], "grpo_format": []}
    for s in seeds:
        d = root / f"seed_{s}"
        core = json.loads((d / "core_report.json").read_text()) if (d / "core_report.json").exists() else {}
        rl: dict = {}
        for p in sorted(d.glob("rl_*report.json")):
            rl.update(json.loads(p.read_text()))
        arms = {"sft": core.get("sft", {}).get("heldout"),
                "grpo_true": rl.get("grpo_true", {}).get("heldout"),
                "grpo_format": rl.get("grpo_format", {}).get("heldout")}
        rep["per_seed"][s] = {}
        for k, a in arms.items():
            if not a:
                continue
            rep["per_seed"][s][k] = {m: a.get(m) for m in ("exact_step_rate", "exact_match", "field_f1", "gate", "n")}
            if a.get("exact_step_rate") is not None:
                vals[k].append(float(a["exact_step_rate"]))
    for k, xs in vals.items():
        m, sd = ms(xs)
        rep[k] = {"n_seeds": len(xs), "mean_exact_step_rate": m, "sd": sd, "values": xs}
    sft = rep["sft"]["mean_exact_step_rate"]
    rep["criterion_sft_in_0.45_0.65"] = None if sft is None else bool(0.45 <= sft <= 0.65)
    a, b = vals["grpo_true"], vals["grpo_format"]
    if len(a) > 1 and len(b) > 1:
        delta = st.mean(a) - st.mean(b)
        two_sigma = 2 * math.sqrt(st.variance(a) / len(a) + st.variance(b) / len(b))
        rep["full_minus_format"] = {"delta": delta, "two_sigma": two_sigma}
        rep["criterion_delta"] = bool(delta >= 0.05 and two_sigma <= 0.04)
    text = json.dumps(rep, indent=1)
    print(text)
    if args.out:
        Path(args.out).write_text(text)


if __name__ == "__main__":
    main()
