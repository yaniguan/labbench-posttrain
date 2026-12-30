"""Print markdown tables from the showcase result files (manifest, leakage, controls, baselines, novel-latent subset, gate, smoke).

    PYTHONPATH=.:src python scripts/showcase/report_tables.py > results/showcase/tables.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _load(path: Path) -> Any:
    return json.loads(path.read_text()) if path.exists() else None


def dataset_table(m: dict) -> list[str]:
    out = ["| Skill | train_sft | train_grpo | dev | test_id | test_ood | rows dropped by dedupe | SFT reference source (train_sft) |",
           "|---|---|---|---|---|---|---|---|"]
    for skill, e in m["skills"].items():
        n = [str(e[s]["n"]) for s in ("train_sft", "train_grpo", "dev", "test_id", "test_ood")]
        dropped = ", ".join(f"{s} {e[s]['dedupe_removed']}" for s in e if e[s].get("dedupe_removed")) or "0"
        src = ", ".join(f"{k} {v}" for k, v in e["train_sft"]["reference_source"].items())
        out.append(f"| {skill} | " + " | ".join(n) + f" | {dropped} | {src} (before dedupe) |")
    return out


def leakage_table(l: dict) -> list[str]:
    keys = ["prompt_hash_disjoint", "scenario_signature_disjoint", "ood_axes", "few_shot_train_sft_only", "prompt_hidden_keys", "canary_scan"]
    out = ["| Skill | " + " | ".join(keys) + " | min latent dist dev / test_id / test_ood | exact latent dups (dev / test_id / test_ood) |",
           "|---|" + "---|" * (len(keys) + 2)]
    for skill, e in l["skills"].items():
        ld = e["latent_distance"]
        dist = " / ".join(f"{ld[s]['min']:.3f}" for s in ("dev", "test_id", "test_ood"))
        dups = " / ".join(f"{ld[s]['n_exact_latent_duplicates']}" for s in ("dev", "test_id", "test_ood"))
        out.append(f"| {skill} | " + " | ".join("pass" if e[k]["pass"] else "FAIL" for k in keys) + f" | {dist} | {dups} |")
    return out


def controls_table(c: dict) -> list[str]:
    out = ["| Skill | Control | n | Mean reward | Strict | Threshold | Result |", "|---|---|---|---|---|---|---|"]
    for skill, e in c["skills"].items():
        for name, v in e["controls"].items():
            thr = ", ".join(f"{k} {val}" for k, val in v["thresholds"].items()) or "-"
            extra = f" (gain vs {v['paired_vs']}: {v['mean_gain_vs_ref']:+.3f})" if "paired_vs" in v else ""
            res = {True: "pass", False: "**FAIL**", None: "-"}[v["pass"]]
            out.append(f"| {skill} | {name}{extra} | {v['n']} | {v['mean_reward']:.3f} | {v['strict_rate']:.3f} | {thr} | {res} |")
    return out


def baseline_table(b: dict) -> list[str]:
    out = ["| Skill | Arm | Kind | dev mean / strict | test_id mean [95% CI] / strict | test_ood mean [95% CI] / strict | s/item |",
           "|---|---|---|---|---|---|---|"]
    for skill, splits in b.items():
        arms = list(splits.get("dev", {}))
        for arm in arms:
            cells = []
            for split in ("dev", "test_id", "test_ood"):
                s = splits.get(split, {}).get(arm)
                if not s:
                    cells.append("-")
                    continue
                lo, hi = s["mean_reward_ci95"]
                ci = f" [{lo:.3f}, {hi:.3f}]" if split != "dev" else ""
                cells.append(f"{s['mean_reward']:.3f}{ci} / {s['strict']:.3f}")
            lat = splits["dev"][arm].get("latency_s_mean")
            out.append(f"| {skill} | {arm} | {splits['dev'][arm].get('kind')} | " + " | ".join(cells) + f" | {lat:.3f} |")
    return out


def latent_novel_table(b: dict) -> list[str]:
    """Overall vs novel-latent subset (eval items whose coarse latent fingerprint is in no train item)."""
    out = ["| Skill | Arm | Split | n all / novel | mean all / novel | strict all / novel |", "|---|---|---|---|---|---|"]
    for skill, splits in b.items():
        for split in ("dev", "test_id", "test_ood"):
            for arm, s in splits.get(split, {}).items():
                n = s.get("latent_novel")
                if not n or not n.get("n_items"):
                    continue
                out.append(f"| {skill} | {arm} | {split} | {s['n_items']} / {n['n_items']} | {s['mean_reward']:.3f} / "
                           f"{n['mean_reward']:.3f} | {s['strict']:.3f} / {n['strict']:.3f} |")
    return out if len(out) > 2 else []


def gate_table(g: dict) -> list[str]:
    crit = ["oracle_mean", "heuristic_strict_id", "heuristic_strict_ood", "base_fewshot_strict", "oracle_gap", "grpo_filter_kept"]
    out = ["| Skill | " + " | ".join(crit) + " | status |", "|---|" + "---|" * (len(crit) + 1)]
    for skill, e in g["skills"].items():
        cells = []
        for k in crit:
            c = e[k]
            val = "" if c["value"] is None else f" {c['value']:.3f}"
            cells.append(f"{c['status']}{val}")
        out.append(f"| {skill} | " + " | ".join(cells) + f" | {e['status']} |")
    return out


def smoke_table(s: dict) -> list[str]:
    out = ["| Step | Exit | Seconds |", "|---|---|---|"]
    for k, v in s["steps"].items():
        out.append(f"| {k} | {v['returncode']} | {v['wall_s']} |")
    for k, v in s["checks"].items():
        out.append(f"| check: {k} | {'pass' if v['pass'] else 'FAIL'} | |")
    out.append(f"| **total** | {'pass' if s['pass'] else 'FAIL'} | {s['wall_s']} |")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="results/showcase")
    ap.add_argument("--data", default="data/showcase")
    args = ap.parse_args(argv)
    r, d = Path(args.results), Path(args.data)
    sections = [
        ("Datasets", _load(d / "manifest.json"), dataset_table),
        ("Leakage", _load(r / "leakage.json"), leakage_table),
        ("Controls (dev)", _load(r / "controls.json"), controls_table),
        ("CPU baselines", _load(r / "baselines_summary.json"), baseline_table),
        ("Protocol: all items vs novel-latent subset", _load(r / "baselines_summary.json"), latent_novel_table),
        ("Headroom gate", _load(r / "headroom_gate.json"), gate_table),
        ("CPU smoke", _load(r / "smoke_cpu.json"), smoke_table),
    ]
    for title, data, fn in sections:
        print(f"### {title}\n")
        print("\n".join(fn(data)) if data else "(not run)")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
