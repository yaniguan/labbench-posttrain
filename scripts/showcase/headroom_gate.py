"""Pre-registered headroom gate (design_spec section 4), evaluated before any training.

Per skill, from results/showcase/baselines_summary.json:

- oracle mean reward on dev >= 0.99;
- best heuristic strict rate <= 0.70 in distribution (dev) and <= 0.50 OOD (test_ood);
- best base few-shot LLM strict rate on dev in [0.03, 0.50]  (pending without a base result);
- oracle minus best non-teacher baseline mean reward on dev >= 0.25
  (non-teacher baselines: heuristics and base LLM arms; oracle-like upper bounds,
  SFT references, and teachers are excluded);
- >= 33% of GRPO candidates pass the variance filter  (pending without a filter report
  in results/showcase/grpo_filter/<skill>.json).

Writes results/showcase/headroom_gate.json. Exit code 1 if any criterion fails;
pending criteria do not fail unless ``--require-complete`` is given (exit 2).

    PYTHONPATH=.:src python scripts/showcase/headroom_gate.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from labpt.showcase.datasets import SKILLS

ORACLE_MIN = 0.99
HEUR_STRICT_ID_MAX = 0.70
HEUR_STRICT_OOD_MAX = 0.50
BASE_STRICT_RANGE = (0.03, 0.50)
GAP_MIN = 0.25
FILTER_KEEP_MIN = 0.33
NON_TEACHER_KINDS = ("heuristic", "base_llm")


def _crit(status: str, value: Any, rule: str, **extra: Any) -> dict[str, Any]:
    return {"status": status, "value": value, "rule": rule, **extra}


def _best(arms: dict[str, Any], kinds: tuple[str, ...], key: str) -> tuple[str | None, float | None]:
    cands = [(a, s[key]) for a, s in arms.items() if s.get("kind") in kinds and s.get(key) is not None]
    if not cands:
        return None, None
    return max(cands, key=lambda t: t[1])


def gate_skill(skill: str, summary: dict[str, Any], filter_dir: Path) -> dict[str, Any]:
    dev = summary.get(skill, {}).get("dev", {})
    ood = summary.get(skill, {}).get("test_ood", {})
    out: dict[str, Any] = {}
    oracle = dev.get("oracle", {}).get("mean_reward")
    out["oracle_mean"] = (
        _crit("pending", None, f">= {ORACLE_MIN}") if oracle is None
        else _crit("pass" if oracle >= ORACLE_MIN else "fail", oracle, f">= {ORACLE_MIN}")
    )
    arm, v = _best(dev, ("heuristic",), "strict")
    out["heuristic_strict_id"] = (
        _crit("pending", None, f"<= {HEUR_STRICT_ID_MAX}") if v is None
        else _crit("pass" if v <= HEUR_STRICT_ID_MAX else "fail", v, f"<= {HEUR_STRICT_ID_MAX}", arm=arm, split="dev")
    )
    arm, v = _best(ood, ("heuristic",), "strict")
    out["heuristic_strict_ood"] = (
        _crit("pending", None, f"<= {HEUR_STRICT_OOD_MAX}") if v is None
        else _crit("pass" if v <= HEUR_STRICT_OOD_MAX else "fail", v, f"<= {HEUR_STRICT_OOD_MAX}", arm=arm, split="test_ood")
    )
    fewshot = {a: s for a, s in dev.items() if s.get("kind") == "base_llm" and int(s.get("few_shot") or 0) > 0}
    arm, v = _best(fewshot, ("base_llm",), "strict")
    lo, hi = BASE_STRICT_RANGE
    out["base_fewshot_strict"] = (
        _crit("pending", None, f"in [{lo}, {hi}]", note="no base few-shot LLM result on dev") if v is None
        else _crit("pass" if lo <= v <= hi else "fail", v, f"in [{lo}, {hi}]", arm=arm)
    )
    arm, v = _best(dev, NON_TEACHER_KINDS, "mean_reward")
    if oracle is None or v is None:
        out["oracle_gap"] = _crit("pending", None, f">= {GAP_MIN}")
    else:
        gap = oracle - v
        has_llm = any(s.get("kind") == "base_llm" for s in dev.values())
        out["oracle_gap"] = _crit("pass" if gap >= GAP_MIN else "fail", gap, f">= {GAP_MIN}", best_arm=arm, best_mean=v,
                                  note=None if has_llm else "base LLM arms not yet included")
    fpath = filter_dir / f"{skill}.json"
    if fpath.exists():
        kept = float(json.loads(fpath.read_text())["kept_fraction"])
        out["grpo_filter_kept"] = _crit("pass" if kept >= FILTER_KEEP_MIN else "fail", kept, f">= {FILTER_KEEP_MIN}")
    else:
        out["grpo_filter_kept"] = _crit("pending", None, f">= {FILTER_KEEP_MIN}", note="no GRPO filter report yet")
    statuses = [c["status"] for c in out.values()]
    out["status"] = "fail" if "fail" in statuses else ("pending" if "pending" in statuses else "pass")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", default="results/showcase/baselines_summary.json")
    ap.add_argument("--filter-dir", default="results/showcase/grpo_filter")
    ap.add_argument("--skills", nargs="+", default=list(SKILLS), choices=SKILLS)
    ap.add_argument("--out", default="results/showcase/headroom_gate.json")
    ap.add_argument("--require-complete", action="store_true", help="exit 2 if any criterion is pending")
    args = ap.parse_args(argv)
    summary = json.loads(Path(args.summary).read_text()) if Path(args.summary).exists() else {}
    report = {"skills": {s: gate_skill(s, summary, Path(args.filter_dir)) for s in args.skills}}
    statuses = [r["status"] for r in report["skills"].values()]
    report["status"] = "fail" if "fail" in statuses else ("pending" if "pending" in statuses else "pass")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1))
    for s, r in report["skills"].items():
        print(f"== {s}: {r['status']}")
        for k, c in r.items():
            if isinstance(c, dict):
                val = "n/a" if c["value"] is None else f"{c['value']:.3f}"
                print(f"  {k:22s} {c['status']:8s} value={val} rule={c['rule']} {c.get('arm') or c.get('best_arm') or ''}")
    print(f"headroom gate: {report['status']} -> {args.out}")
    if report["status"] == "fail":
        return 1
    if report["status"] == "pending" and args.require_complete:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
