"""Zero-variance group fraction in the committed exp18 runs (#79 pre-check).

Reads `zero_variance_group_fraction_curve` from the committed
`results/posttrain/exp18_*_seed*.json` logs (Qwen3-1.7B, 30 steps, 6 prompts
x group 6) and reports the per-arm mean over steps and seeds. #79's kill rule
says to drop the mixed-policy idea if this fraction for the existing GSPO arm
is already below 20 percent.

    python scripts/posttrain/summarize_zero_variance.py
"""
from __future__ import annotations

import argparse
import json
import re
import statistics as st
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "posttrain"
KILL_THRESHOLD = 0.20
_NAME_RE = re.compile(r"^exp18_(?P<arm>.+)_seed(?P<seed>\d+)\.json$")


def summarize(results_dir: Path = RESULTS) -> dict[str, Any]:
    arms: dict[str, dict[int, list[float]]] = {}
    files: list[str] = []
    for p in sorted(results_dir.glob("exp18_*_seed*.json")):
        m = _NAME_RE.match(p.name)
        if not m:
            continue
        curve = json.loads(p.read_text(encoding="utf-8")).get("zero_variance_group_fraction_curve")
        if not curve:
            continue
        arms.setdefault(m.group("arm"), {})[int(m.group("seed"))] = [float(x) for x in curve]
        files.append(str(p.relative_to(ROOT)))
    out: dict[str, Any] = {}
    for arm, seeds in sorted(arms.items()):
        per_seed = {s: round(st.mean(c), 4) for s, c in sorted(seeds.items())}
        all_steps = [x for c in seeds.values() for x in c]
        out[arm] = {
            "seeds": sorted(seeds),
            "n_steps_per_seed": sorted({len(c) for c in seeds.values()}),
            "per_seed_mean": per_seed,
            "mean": round(st.mean(all_steps), 4),
            "min_seed_mean": min(per_seed.values()),
            "max_seed_mean": max(per_seed.values()),
            "first5_steps_mean": round(st.mean(x for c in seeds.values() for x in c[:5]), 4),
            "last5_steps_mean": round(st.mean(x for c in seeds.values() for x in c[-5:]), 4),
        }
    gspo = out.get("gspo_true", {}).get("mean")
    return {
        "source_files": files,
        "arms": out,
        "kill_rule": {
            "rule": "drop #79 if the gspo_true zero-variance group fraction is below 0.20",
            "gspo_true_mean": gspo,
            "threshold": KILL_THRESHOLD,
            "kill": None if gspo is None else bool(gspo < KILL_THRESHOLD),
        },
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results-dir", default=str(RESULTS))
    ap.add_argument("--output", default=str(RESULTS / "exp18_zero_variance_summary.json"))
    args = ap.parse_args(argv)
    report = summarize(Path(args.results_dir))
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for arm, d in report["arms"].items():
        print(f"{arm:24s} mean {d['mean']:.4f}  per seed {d['per_seed_mean']}")
    print(f"kill: {report['kill_rule']['kill']}")
    return report


if __name__ == "__main__":
    main()
