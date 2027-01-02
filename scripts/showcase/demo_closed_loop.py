"""Closed-loop demo: design -> protocol -> faulted execution -> recovery -> next design round.

Each scenario chains one held-out item of each skill (same index ``k`` in the
chosen split) and runs every policy through the same loop:

1. **Design, round 1.** The policy proposes a batch for the design item; the
   verifier scores it on the hidden landscape.
2. **Protocol.** The policy writes the plate-preparation protocol for the
   protocol item; ``liquid_sim`` executes and verifies it. If it does not strict-pass,
   the plate is not run and the round yields no measurements.
3. **Execution with fault injection, then recovery.** The run of the recovery
   item has injected faults (its trace is what the policy sees). The policy
   diagnoses and patches; the verifier replays the hidden fault state. If the
   recovery does not strict-pass, QC rejects the plate and the round's
   measurements are discarded.
4. **Design, round 2.** Accepted measurements (noisy draws from the hidden
   landscape at the feasible round-1 points) are appended to the observations,
   and the policy proposes the next batch. The script reports the normalized regret
   ``(f* - best true value) / span`` before, after round 1, and after round 2.

The coupling between the stages (the two QC rules above) is a scripted rule:
the three stages use separate generator items, so the faults in step 3 are not
injected into the protocol written in step 2.

Policies: ``oracle`` (hidden truth; the upper bound), ``teacher`` (protocol:
regex heuristic, recovery: likelihood search, design: Laplace teacher),
``heuristic`` (regex / threshold / GP-EI), and ``base`` / ``trained`` LLM
checkpoints (``--base-model``, ``--trained-model``). Without models (reference
mode) only the CPU policies run.

Writes ``<out>/closed_loop.json`` and ``<out>/closed_loop.md``.

    PYTHONPATH=.:src python scripts/showcase/demo_closed_loop.py --n-scenarios 3
    PYTHONPATH=.:src python scripts/showcase/demo_closed_loop.py --base-model Qwen/Qwen3-1.7B --trained-model runs/showcase/full/grpo/hf
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from labpt.showcase.arms import cpu_arms, skill_token_budget
from labpt.showcase.datasets import load_split
from labpt.showcase.evaluation import render_chat, score_output
from labpt.showcase.prompts import format_prompt
from labpt.showcase.skill3_design import landscape_from_item, public_item

CPU_POLICIES: dict[str, dict[str, str]] = {
    "oracle": {"design": "oracle", "protocol": "oracle", "recovery": "oracle"},
    "teacher": {"design": "teacher_laplace", "protocol": "heuristic_regex", "recovery": "teacher_search"},
    "heuristic": {"design": "gp_ei", "protocol": "heuristic_regex", "recovery": "heuristic_threshold"},
}
SKILL_ORDER = ("design", "protocol", "recovery")

Policy = Callable[[str, Mapping[str, Any]], Any]


def cpu_policy(name: str) -> Policy:
    arms = {s: cpu_arms(s) for s in SKILL_ORDER}

    def run(skill: str, row: Mapping[str, Any]) -> Any:
        return arms[skill][CPU_POLICIES[name][skill]][1](row)

    return run


class ModelPolicy:
    """Greedy LLM policy: same chat prompt and token budget as the evals."""

    def __init__(self, path: str, data: str, engine: str) -> None:
        from labpt.showcase.gen_engine import FastGenerator, load_for_engine

        self.model, self.tok = load_for_engine(path, engine)
        self.gen = FastGenerator(self.model, self.tok, engine=engine, model_path=path)
        self.budget = {s: int(skill_token_budget(load_split(data, s, "train_sft", 2000), self.tok)["budget"]) for s in SKILL_ORDER}

    def __call__(self, skill: str, row: Mapping[str, Any]) -> Any:
        prompt = render_chat(self.tok, format_prompt(row))
        return self.gen.generate([prompt], self.budget[skill])[0][0]["text"]


def _short(output: Any, n: int = 240) -> str:
    text = output if isinstance(output, str) else json.dumps(output, separators=(",", ":"))
    return text[:n] + (" ..." if len(text) > n else "")


def _validated_batch(item: Mapping[str, Any], output: Any) -> tuple[list[dict[str, Any]], str | None]:
    from labpt.showcase.skill3_design.verifier import parse_skill3_output, validate_schema

    obj, err = parse_skill3_output(output)
    if obj is None:
        return [], err
    err = validate_schema(item, obj)
    if err is not None:
        return [], err
    batch_size = int(item["input"]["budget"]["batch_size"])
    batch = obj["next_batch"]
    if len(batch) != batch_size:
        return [], f"next_batch has {len(batch)} points, expected {batch_size}"
    return [dict(p) for p in batch], None


def _stage(skill: str, row: Mapping[str, Any], policy: Policy) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        output = policy(skill, row)
    except Exception as exc:  # noqa: BLE001 - a crashing policy scores zero in the demo
        output = f"policy error: {exc!r}"
    res = score_output(row, output)
    return {
        "reward": round(float(res["total"]), 4), "strict": bool(res["strict_pass"]), "parsed": bool(res["parsed"]),
        "error": res.get("error"), "components": {k: round(float(v), 3) for k, v in (res.get("components") or {}).items()},
        "seconds": round(time.perf_counter() - t0, 3), "output_excerpt": _short(output), "_output": output,
    }


def run_scenario(k: int, rows: Mapping[str, Mapping[str, Any]], name: str, policy: Policy, seed: int) -> dict[str, Any]:
    design = rows["design"]
    land = landscape_from_item(design)
    hidden = design["hidden"]
    f_star, span = float(hidden["f_star"]), float(hidden["span"])

    def regret(v: float) -> float:
        return round(float((f_star - v) / span), 4)

    best = max(land.evaluate_true(o["x"]) for o in design["input"]["observations"])
    out: dict[str, Any] = {"scenario": k, "policy": name, "items": {s: rows[s]["id"] for s in SKILL_ORDER},
                           "regret_start": regret(best)}

    d1 = _stage("design", design, policy)
    batch1, _ = _validated_batch(design, d1.pop("_output"))
    pts = [p for p in batch1 if land.point_feasible(p)[0]]
    if pts:
        d1["batch_best_regret"] = regret(max(land.evaluate_true(p) for p in pts))
    d1["n_feasible_points"] = len(pts)
    out["design_round1"] = d1

    prot = _stage("protocol", rows["protocol"], policy)
    prot.pop("_output")
    out["protocol"] = prot
    rec = _stage("recovery", rows["recovery"], policy)
    rec.pop("_output")
    out["recovery"] = rec

    accepted = bool(prot["strict"] and rec["strict"])
    out["measurements_accepted"] = accepted
    out["qc_reason"] = "accepted" if accepted else ("protocol failed: plate not run" if not prot["strict"] else "recovery failed: plate rejected by QC")

    state = copy.deepcopy(design)
    rng = np.random.default_rng([int(design.get("seed", 0)), seed, k])
    if accepted:
        for p in pts:
            x = {n: float(p[n]) for n in land.names}
            state["input"]["observations"].append({"x": x, "y": float(land.observe_noisy(x, rng)), "replicate": 0})
            best = max(best, land.evaluate_true(x))
    out["regret_after_round1"] = regret(best)

    state["input"]["budget"]["rounds_left"] = max(1, int(state["input"]["budget"].get("rounds_left", 2)) - 1)
    t0 = time.perf_counter()
    try:
        out2 = policy("design", state if name == "oracle" else public_item(state))
    except Exception as exc:  # noqa: BLE001
        out2 = f"policy error: {exc!r}"
    batch2, err2 = _validated_batch(state, out2)
    pts2 = [p for p in batch2 if land.point_feasible(p)[0]]
    d2: dict[str, Any] = {
        "valid_schema": err2 is None,
        "error": err2,
        "n_feasible_points": len(pts2),
        "measurements_accepted": bool(accepted and err2 is None),
        "seconds": round(time.perf_counter() - t0, 3),
        "output_excerpt": _short(out2),
    }
    if pts2:
        b2 = max(land.evaluate_true(p) for p in pts2)
        d2["batch_best_regret"] = regret(b2)
        if accepted:
            best = max(best, b2)
    out["design_round2"] = d2
    out["regret_final"] = regret(best)
    return out


def to_markdown(report: Mapping[str, Any]) -> str:
    lines = ["# Closed-loop demo", "",
             f"Split `{report['split']}`, {report['n_scenarios']} scenarios. Regret is (f* - best true value) / span; lower is better.",
             "Measurements count only if the batch passes schema/size validation and both protocol and recovery strict-pass.", "",
             "| Scenario | Policy | design r1 reward / strict | protocol reward / strict | recovery reward / strict | QC | regret start -> r1 -> r2 |",
             "|---|---|---|---|---|---|---|"]
    for s in report["scenarios"]:
        d, p, r = s["design_round1"], s["protocol"], s["recovery"]
        lines.append(f"| {s['scenario']} | {s['policy']} | {d['reward']:.3f} / {int(d['strict'])} | {p['reward']:.3f} / {int(p['strict'])} | "
                     f"{r['reward']:.3f} / {int(r['strict'])} | {s['qc_reason']} | {s['regret_start']:.3f} -> {s['regret_after_round1']:.3f} -> {s['regret_final']:.3f} |")
    lines += ["", "| Policy | mean final regret | accepted rounds | protocol strict | recovery strict | design r1 strict |", "|---|---|---|---|---|---|"]
    for name, agg in report["by_policy"].items():
        lines.append(f"| {name} | {agg['mean_final_regret']:.3f} | {agg['accepted']}/{agg['n']} | {agg['protocol_strict']}/{agg['n']} | "
                     f"{agg['recovery_strict']}/{agg['n']} | {agg['design_strict']}/{agg['n']} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    from labpt.showcase.gen_engine import CLI_ENGINES

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/showcase")
    ap.add_argument("--split", default="test_id", choices=("dev", "test_id", "test_ood"))
    ap.add_argument("--n-scenarios", type=int, default=3)
    ap.add_argument("--start", type=int, default=0, help="index of the first scenario item")
    ap.add_argument("--policies", nargs="+", default=list(CPU_POLICIES), help="CPU policies to include")
    ap.add_argument("--base-model")
    ap.add_argument("--trained-model")
    ap.add_argument("--engine", default="auto", choices=CLI_ENGINES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/showcase/demo_closed_loop")
    args = ap.parse_args(argv)

    n = args.start + args.n_scenarios
    items = {s: load_split(args.data, s, args.split, n)[args.start:n] for s in SKILL_ORDER}
    policies: dict[str, Policy] = {p: cpu_policy(p) for p in args.policies if p in CPU_POLICIES}
    if args.base_model:
        policies["base"] = ModelPolicy(args.base_model, args.data, args.engine)
    if args.trained_model:
        policies["trained"] = ModelPolicy(args.trained_model, args.data, args.engine)

    t0 = time.time()
    scenarios = []
    for k in range(min(len(v) for v in items.values())):
        rows = {s: items[s][k] for s in SKILL_ORDER}
        for name, pol in policies.items():
            res = run_scenario(args.start + k, rows, name, pol, args.seed)
            scenarios.append(res)
            print(f"scenario {args.start + k} {name}: design r1 {res['design_round1']['reward']:.3f}, protocol {res['protocol']['reward']:.3f}"
                  f" ({res['protocol']['strict']}), recovery {res['recovery']['reward']:.3f} ({res['recovery']['strict']}), "
                  f"regret {res['regret_start']:.3f} -> {res['regret_after_round1']:.3f} -> {res['regret_final']:.3f}", flush=True)
    by_policy: dict[str, Any] = {}
    for name in policies:
        ss = [s for s in scenarios if s["policy"] == name]
        by_policy[name] = {
            "n": len(ss), "mean_final_regret": float(np.mean([s["regret_final"] for s in ss])) if ss else None,
            "accepted": sum(s["measurements_accepted"] for s in ss), "protocol_strict": sum(s["protocol"]["strict"] for s in ss),
            "recovery_strict": sum(s["recovery"]["strict"] for s in ss), "design_strict": sum(s["design_round1"]["strict"] for s in ss),
        }
    report = {"split": args.split, "n_scenarios": args.n_scenarios, "policies": list(policies), "models": {"base": args.base_model, "trained": args.trained_model},
              "mode": "models" if (args.base_model or args.trained_model) else "reference", "wall_s": round(time.time() - t0, 1),
              "scenarios": scenarios, "by_policy": by_policy}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "closed_loop.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    (out / "closed_loop.md").write_text(to_markdown(report))
    print(f"-> {out / 'closed_loop.json'}, {out / 'closed_loop.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
