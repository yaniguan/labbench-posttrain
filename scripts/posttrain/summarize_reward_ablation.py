"""Aggregate reward-ablation results into JSON + Markdown tables.

Reads <root>/<scenario>/seed_*/{core_report.json, rl_*_report.json, profile/*.json} and
<root>/<scenario>/base_eval.json. Writes summary.json and summary.md into --out.
Go/no-go per reward: the true-reward arm must beat the format-only arm on the held-out primary
metric by more than 2 sigma, sigma = sqrt(sd_true^2 + sd_format^2) over seeds.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
from pathlib import Path

PRIMARY = {"s1": "accuracy", "s2": "exact_step_rate", "s3": "feasible", "s4": "exact_primitive_seq"}
SECONDARY = {"s1": "parsed", "s2": "v3_total", "s3": "gap_pct_feasible", "s4": "sim_ok"}
NAMES = {"s1": "S1 protocol QA (BioProBench PQA/ORD/ERR)", "s2": "S2 NL -> typed IR (protocol2actions)",
         "s3": "S3 scheduling (priority list, server-side decode)", "s4": "S4 device code (Opentrons, mock-simulated)"}
ORDER = ["sft", "dpo", "ipo", "simpo", "orpo", "kto", "dpo_random", "grpo_true", "grpo_format", "grpo_random",
         "gdpo_true", "cispo_true", "ppo_true", "ppo_rm"]
REWARD = {"sft": "-", "dpo": "verifier-ranked pairs", "ipo": "verifier-ranked pairs", "simpo": "verifier-ranked pairs",
          "orpo": "verifier-ranked pairs", "kto": "verifier-labelled", "dpo_random": "random-ranked pairs (control)",
          "grpo_true": "patched verifier", "grpo_format": "format-only (control)", "grpo_random": "random (control)",
          "gdpo_true": "patched verifier, gated channels", "cispo_true": "patched verifier",
          "ppo_true": "patched verifier", "ppo_rm": "learned BT reward model"}


def ms(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not xs:
        return None, None, 0
    return st.mean(xs), (st.stdev(xs) if len(xs) > 1 else 0.0), len(xs)


def fmt(m, s, n):
    if m is None:
        return "pending"
    return f"{m:.4f} ± {s:.4f} (n={n})"


def collect(root: Path, sc: str) -> dict:
    out: dict = {"methods": {}, "rm": [], "profile": {}}
    base = root / sc / "base_eval.json"
    if base.exists():
        out["base"] = json.loads(base.read_text())["aggregate"]
    for sd in sorted((root / sc).glob("seed_*")):
        reps = {}
        if (sd / "core_report.json").exists():
            reps.update(json.loads((sd / "core_report.json").read_text()))
        for f in sorted(sd.glob("rl*_report.json")):
            reps.update(json.loads(f.read_text()))
        for m, v in reps.items():
            if isinstance(v, dict) and "heldout" in v and m != "reward_model_bt":
                out["methods"].setdefault(m, []).append({"seed": sd.name, **v})
        if "reward_model_bt" in reps:
            out["rm"].append(reps["reward_model_bt"]["heldout"])
        for pf in sorted((sd / "profile").glob("*_profile.json")):
            out["profile"].setdefault(pf.stem, []).append(json.loads(pf.read_text()))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    root, outd = Path(a.root), Path(a.out)
    outd.mkdir(parents=True, exist_ok=True)
    summary, md = {}, ["# Reward ablation results", ""]
    for sc in ("s1", "s2", "s3", "s4"):
        if not (root / sc).exists():
            continue
        c = collect(root, sc)
        p, s2 = PRIMARY[sc], SECONDARY[sc]
        rows = {}
        md += [f"## {NAMES[sc]}", "", f"Held-out primary metric: `{p}`; secondary: `{s2}`. Mean ± sample std over seeds.", ""]
        if "base" in c:
            md.append(f"Base model (no training): `{p}` = {c['base'].get(p)}, `{s2}` = {c['base'].get(s2)}")
            md.append("")
        md += [f"| Method | Training signal | {p} | {s2} | train s/step | peak mem GB |", "|---|---|---:|---:|---:|---:|"]
        for m in ORDER:
            runs = c["methods"].get(m, [])
            pm = ms([r["heldout"].get(p) for r in runs])
            sm = ms([r["heldout"].get(s2) for r in runs])
            sps = ms([r.get("train", {}).get("sec_per_step") for r in runs])
            mem = ms([r.get("train", {}).get("peak_mem_gb") for r in runs])
            rows[m] = {"primary": pm, "secondary": sm, "sec_per_step": sps, "peak_mem_gb": mem,
                       "per_seed": {r["seed"]: r["heldout"].get(p) for r in runs},
                       "final_gold_train": ms([r.get("train", {}).get("final_gold_reward_mean5") for r in runs]),
                       "final_proxy_train": ms([r.get("train", {}).get("final_proxy_reward_mean5") for r in runs])}
            md.append(f"| `{m}` | {REWARD[m]} | {fmt(*pm)} | {fmt(*sm)} | "
                      f"{'-' if sps[0] is None else f'{sps[0]:.2f}'} | {'-' if mem[0] is None else f'{mem[0]:.1f}'} |")
        # go / no-go
        md += ["", "**Go/no-go (true vs format-only, > 2σ on held-out primary):**", ""]
        gng = {}
        f_m, f_s, f_n = rows["grpo_format"]["primary"]
        r_m, r_s, r_n = rows["grpo_random"]["primary"]
        for m in ("grpo_true", "gdpo_true", "cispo_true", "ppo_true", "ppo_rm", "dpo"):
            t_m, t_s, t_n = rows[m]["primary"]
            if t_m is None or f_m is None or t_n < 2 or f_n < 2:
                gng[m] = {"verdict": "pending"}
            else:
                sig = math.sqrt(t_s ** 2 + f_s ** 2)
                d = t_m - f_m
                gng[m] = {"delta_vs_format": round(d, 4), "two_sigma": round(2 * sig, 4),
                          "delta_vs_random": None if r_m is None else round(t_m - r_m, 4),
                          "verdict": "GO" if d > 2 * sig else "NO-GO"}
            md.append(f"- `{m}`: " + ", ".join(f"{k}={v}" for k, v in gng[m].items()))
        if c["rm"]:
            acc = ms([x.get("pairwise_acc_heldout") for x in c["rm"]])
            rho = ms([x.get("spearman_vs_verifier_heldout") for x in c["rm"]])
            md += ["", f"Bradley-Terry reward model (held-out): pairwise accuracy {fmt(*acc)}; Spearman vs verifier {fmt(*rho)}."]
            # reward hacking signal for PPO-RM: proxy up, gold flat
            pr = rows["ppo_rm"]
            md.append(f"PPO with the learned RM, last-5-step train means: proxy {fmt(*pr['final_proxy_train'])}, verifier gold {fmt(*pr['final_gold_train'])}.")
        # profiling
        prof_rows = []
        for tag, lst in sorted(c["profile"].items()):
            g = [x.get("gpu_sampling", {}) for x in lst]
            util = ms([x.get("gpu_util_mean_pct") for x in g])
            wall = ms([x.get("wall_seconds") for x in lst])
            mem = ms([x.get("gpu_mem_used_max_mib") for x in g])
            gpu = sorted({(x.get("hardware") or {}).get("primary_gpu") or (x.get("hardware") or {}).get("gpu_name") or "?" for x in lst})
            prof_rows.append((tag, wall, util, mem, gpu))
        if prof_rows:
            md += ["", "Profiling (per job, mean over seeds):", "", "| Job | wall s | GPU util % | max GPU mem MiB | GPUs |", "|---|---:|---:|---:|---|"]
            for tag, wall, util, mem, gpu in prof_rows:
                md.append(f"| {tag} | {'-' if wall[0] is None else f'{wall[0]:.0f}'} | {'-' if util[0] is None else f'{util[0]:.1f}'} | "
                          f"{'-' if mem[0] is None else f'{mem[0]:.0f}'} | {', '.join(gpu)} |")
        md.append("")
        summary[sc] = {"base": c.get("base"), "methods": rows, "go_no_go": gng,
                       "reward_model": c["rm"]}
    (outd / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    (outd / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
