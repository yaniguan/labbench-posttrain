"""CALiSol LCB surrogate vs held-out oracle, steps 1 and 2 of #80 (CPU, no policy).

Step 1: fit a 5-member GBM ensemble on train DOIs and one oracle GBM on val
DOIs. Report each model's Spearman correlation with measured log conductivity
on test DOIs, binned by distance to the nearest train record.

Step 2: for every test `calisol_design` task, sample candidates by perturbing
train records (no policy needed), select the top designs under
`mean - k * std` for k in {0, 0.5, 1, 2}, and report held-out oracle
conductivity, the current `calisol_design` reward, and novelty, next to the
`best_constant_train` and `nearest_train_record` lookups.

    python scripts/posttrain/calisol_lcb_oracle.py
    python scripts/posttrain/calisol_lcb_oracle.py --n-candidates 400 --n-select 40 --output-dir outputs/lcb
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bioenvs.calisol import (  # noqa: E402
    CALiSolDesign,
    best_constant_train_design_answer,
    load_clean_calisol_records,
    nearest_train_design_answer,
)
from bioenvs.calisol_surrogate import (  # noqa: E402
    TrainAtlasIndex,
    design_answer,
    fit_ensemble,
    fit_oracle,
    log_k,
    vtf_features,
)
from common.run_meta import build_run_meta  # noqa: E402

OUT_DIR = ROOT / "results" / "posttrain" / "calisol_lcb_oracle"
# Distance bins (same units as `bioenvs.calisol.formulation_distance`). Fixed before looking at oracle scores.
DIST_BINS = ((0.0, 0.1, "near"), (0.1, 0.4, "mid"), (0.4, 0.7, "far"), (0.7, math.inf, "very_far"))
FAR_BINS = ("far", "very_far")
K_GRID = (0.0, 0.5, 1.0, 2.0)
# Committed lookup baselines and GDPO on calisol_design test (results/posttrain/README.md).
COMMITTED = {"best_constant_train": 0.0699, "nearest_train_record": 0.0860, "gdpo": 0.0860}


def _spearman(pred: np.ndarray, y: np.ndarray) -> float | None:
    if len(y) < 3 or np.allclose(y, y[0]) or np.allclose(pred, pred[0]):
        return None
    return round(float(spearmanr(pred, y)[0]), 4)


def step1(ens, oracle, oracle_space, index: TrainAtlasIndex) -> dict[str, Any]:
    test = [r for r in load_clean_calisol_records() if r["split"] == "test"]
    y = log_k(test)
    member_preds = ens.predict_members(test)
    preds = {f"member_{i}": member_preds[i] for i in range(member_preds.shape[0])}
    preds["ensemble_mean"] = member_preds.mean(axis=0)
    preds["oracle"] = oracle.predict(vtf_features(test, oracle_space))
    dist = np.array([index.nearest_distance(r["salt"], r["c"], r["solvents"], r["T_K"]) for r in test])
    bins: dict[str, Any] = {}
    for lo, hi, name in DIST_BINS:
        m = (dist >= lo) & (dist < hi)
        bins[name] = {
            "range": [lo, None if math.isinf(hi) else hi],
            "n": int(m.sum()),
            "n_dois": len({test[i]["doi"] for i in np.nonzero(m)[0]}),
            "spearman": {k: _spearman(v[m], y[m]) for k, v in preds.items()},
        }
    overall = {k: _spearman(v, y) for k, v in preds.items()}
    far_mask = np.isin(
        np.array([next(n for lo, hi, n in DIST_BINS if lo <= d < hi) for d in dist]), FAR_BINS
    )
    return {
        "n_test_records": len(test),
        "n_test_dois": len({r["doi"] for r in test}),
        "overall_spearman": overall,
        "far_from_train_spearman": {k: _spearman(v[far_mask], y[far_mask]) for k, v in preds.items()},
        "n_far_from_train": int(far_mask.sum()),
        "distance_bins": bins,
        "ensemble_std_log_k_mean": round(float(member_preds.std(axis=0).mean()), 4),
    }


def _candidate_pool(info: dict[str, Any], n: int, rng: np.random.Generator) -> list[dict[str, Any]]:
    """Train records allowed by the task, plus random perturbations of them."""
    salts = set(info["candidate_salts"])
    solvs = sorted(info["candidate_solvents"])
    pool = [
        r for r in load_clean_calisol_records()
        if r["split"] == "train"
        and r["c_units"] == info["c_units"]
        and r["solvent_ratio_type"] == info["solvent_ratio_type"]
        and r["salt"] in salts
        and set(r["solvents"]).issubset(set(solvs))
    ]
    if not pool:
        return []
    salt_list = sorted(salts)
    out: list[dict[str, Any]] = []
    for _ in range(n):
        base = pool[int(rng.integers(len(pool)))]
        salt, c, solv = base["salt"], float(base["c"]), dict(base["solvents"])
        if rng.random() < 0.75:   # 25% of candidates copy a train record unchanged
            c = float(np.clip(c * math.exp(rng.normal(0.0, 0.35)), 0.05, 4.5))
            if rng.random() < 0.5:
                keys = sorted(set(solv) | {solvs[int(rng.integers(len(solvs)))]})
                lam = float(rng.uniform(0.1, 0.5))
                mix = rng.dirichlet(np.ones(len(keys)))
                solv = {k: (1 - lam) * solv.get(k, 0.0) + lam * float(w) for k, w in zip(keys, mix)}
            if rng.random() < 0.2:
                salt = salt_list[int(rng.integers(len(salt_list)))]
        solv = {k: round(v, 3) for k, v in solv.items() if v >= 0.0005}
        tot = sum(solv.values())
        solv = {k: round(v / tot, 4) for k, v in solv.items()}
        drift = round(1.0 - sum(solv.values()), 4)
        top = max(solv, key=solv.get)
        solv[top] = round(solv[top] + drift, 4)
        out.append({
            "salt": salt,
            "c": round(c, 3),
            "c_units": info["c_units"],
            "solvent_ratio_type": info["solvent_ratio_type"],
            "solvents": solv,
        })
    return out


def _score_designs(designs, samples, env, oracle, oracle_space, index) -> dict[str, Any]:
    """`designs` and `samples` are parallel lists (one design per row)."""
    recs = [{**d, "T_K": float(s.info["target_T_K"])} for d, s in zip(designs, samples)]
    k_oracle = np.exp(oracle.predict(vtf_features(recs, oracle_space)))
    k_max = np.array([float(s.info["k_max"]) for s in samples])
    rewards = [env.score(s, design_answer(d)).value for d, s in zip(designs, samples)]
    dists = [index.nearest_distance(d["salt"], d["c"], d["solvents"], r["T_K"]) for d, r in zip(designs, recs)]
    absent = [not index.in_atlas(d) for d in designs]
    return {
        "n": len(designs),
        "oracle_k_mS_cm_mean": round(float(k_oracle.mean()), 4),
        "oracle_k_over_task_k_max_mean": round(float((k_oracle / k_max).mean()), 4),
        "calisol_design_reward_mean": round(float(st.mean(rewards)), 4),
        "nearest_train_distance_mean": round(float(st.mean(dists)), 4),
        "fraction_absent_from_atlas": round(sum(absent) / max(len(absent), 1), 4),
    }


def step2(ens, oracle, oracle_space, index, *, n_candidates: int, n_select: int, seed: int) -> dict[str, Any]:
    env = CALiSolDesign(split="test", seed=0, reward_version="v2")
    samples = [env.sample(i) for i in range(len(env))]
    n_tasks = len(samples)
    rng = np.random.default_rng(seed)
    per_task_cand = [n_candidates // n_tasks + (i < n_candidates % n_tasks) for i in range(n_tasks)]
    per_task_sel = [n_select // n_tasks + (i < n_select % n_tasks) for i in range(n_tasks)]

    pools = [_candidate_pool(s.info, n, rng) for s, n in zip(samples, per_task_cand)]
    arms: dict[str, Any] = {}
    for k in K_GRID:
        designs, d_samples, top1, top1_samples = [], [], [], []
        for s, pool, m in zip(samples, pools, per_task_sel):
            if not pool:
                continue
            recs = [{**d, "T_K": float(s.info["target_T_K"])} for d in pool]
            lcb = ens.lcb(recs, k)
            # Several candidates can be identical; keep distinct formulations only.
            seen: set[str] = set()
            for j in np.argsort(-lcb, kind="stable"):
                key = json.dumps(pool[j], sort_keys=True)
                if key in seen:
                    continue
                if not seen:
                    top1.append(pool[j])
                    top1_samples.append(s)
                seen.add(key)
                designs.append(pool[j])
                d_samples.append(s)
                if len(seen) >= m:
                    break
        arms[f"lcb_k{k:g}"] = _score_designs(designs, d_samples, env, oracle, oracle_space, index)
        # One design per task, like-for-like with the lookup baselines below.
        arms[f"lcb_k{k:g}_top1"] = _score_designs(top1, top1_samples, env, oracle, oracle_space, index)

    const = best_constant_train_design_answer()
    const_designs = [
        {**const, "c_units": s.info["c_units"], "solvent_ratio_type": s.info["solvent_ratio_type"]} for s in samples
    ]
    near_designs = [nearest_train_design_answer(s.info) for s in samples]
    arms["best_constant_train"] = _score_designs(const_designs, samples, env, oracle, oracle_space, index)
    arms["nearest_train_record"] = _score_designs(near_designs, samples, env, oracle, oracle_space, index)
    arms["random_candidate"] = _score_designs(
        [p[0] for p in pools if p], [s for s, p in zip(samples, pools) if p], env, oracle, oracle_space, index
    )
    return {
        "n_test_design_tasks": n_tasks,
        "n_candidates_total": int(sum(len(p) for p in pools)),
        "n_select_target": n_select,
        "arms": arms,
    }


def criteria(s1: dict[str, Any], s2: dict[str, Any]) -> dict[str, Any]:
    far = s1["far_from_train_spearman"].get("oracle")
    near_oracle = s2["arms"]["nearest_train_record"]["oracle_k_mS_cm_mean"]
    lcb_ok = {
        name: (a["oracle_k_mS_cm_mean"] > near_oracle and a["fraction_absent_from_atlas"] >= 0.30)
        for name, a in s2["arms"].items()
        if name.startswith("lcb_k") and float(name[len("lcb_k"):].removesuffix("_top1")) >= 1.0
    }
    return {
        "oracle_far_from_train_spearman": far,
        "oracle_far_spearman_ge_0_5": far is not None and far >= 0.5,
        "kill_oracle_far_spearman_lt_0_3": far is not None and far < 0.3,
        "lcb_k_ge_1_beats_nearest_on_oracle_with_30pct_novel": lcb_ok,
        "note": "The GDPO-with-LCB arm (3 seeds, Qwen3-1.7B) is not run here; it needs a GPU node.",
    }


def render_markdown(report: dict[str, Any]) -> str:
    s1, s2, c = report["step1"], report["step2"], report["criteria"]
    lines = [
        "# CALiSol LCB surrogate vs held-out oracle (#80, steps 1-2, CPU)",
        "",
        f"Ensemble: {report['config']['n_members']} GBMs on train DOIs. Oracle: 1 GBM on val DOIs. "
        f"Test: {s1['n_test_records']} records from {s1['n_test_dois']} DOIs.",
        "",
        "## Step 1: Spearman with measured log k on test DOIs, by distance to the nearest train record",
        "",
        "| bin | range | n | DOIs | ensemble mean | oracle |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for name, b in s1["distance_bins"].items():
        hi = "inf" if b["range"][1] is None else b["range"][1]
        sp = b["spearman"]
        fmt = lambda v: "n/a" if v is None else f"{v:.4f}"  # noqa: E731
        lines.append(
            f"| {name} | [{b['range'][0]}, {hi}) | {b['n']} | {b['n_dois']} | "
            f"{fmt(sp['ensemble_mean'])} | {fmt(sp['oracle'])} |"
        )
    o = s1["overall_spearman"]
    lines += [
        f"| all | | {s1['n_test_records']} | {s1['n_test_dois']} | {o['ensemble_mean']:.4f} | {o['oracle']:.4f} |",
        "",
        f"Far from train (far + very_far, n={s1['n_far_from_train']}): oracle Spearman "
        f"{s1['far_from_train_spearman']['oracle']}, ensemble {s1['far_from_train_spearman']['ensemble_mean']}.",
        "",
        f"## Step 2: top designs from {s2['n_candidates_total']} candidates over "
        f"{s2['n_test_design_tasks']} test design tasks",
        "",
        "| arm | n | oracle k (mS/cm) | oracle k / task k_max | calisol_design reward | "
        "dist. to nearest train | absent from atlas |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, a in s2["arms"].items():
        lines.append(
            f"| {name} | {a['n']} | {a['oracle_k_mS_cm_mean']:.4f} | {a['oracle_k_over_task_k_max_mean']:.4f} | "
            f"{a['calisol_design_reward_mean']:.4f} | {a['nearest_train_distance_mean']:.4f} | "
            f"{a['fraction_absent_from_atlas']:.4f} |"
        )
    lines += [
        "",
        f"Committed references on the same test tasks: best_constant_train {COMMITTED['best_constant_train']}, "
        f"nearest_train_record {COMMITTED['nearest_train_record']}, GDPO {COMMITTED['gdpo']} "
        "(results/posttrain/README.md).",
        "",
        "## Criteria",
        "",
        "```json",
        json.dumps(c, indent=2),
        "```",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n-members", type=int, default=5)
    ap.add_argument("--n-candidates", type=int, default=2000)
    ap.add_argument("--n-select", type=int, default=100)
    ap.add_argument("--n-estimators", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output-dir", default=str(OUT_DIR))
    args = ap.parse_args(argv)

    gbm = {"n_estimators": args.n_estimators}
    ens = fit_ensemble(n_members=args.n_members, seed=args.seed, gbm_kwargs=gbm)
    oracle, oracle_space, oracle_dois = fit_oracle(seed=args.seed, gbm_kwargs=gbm)
    assert not (ens.fit_dois & oracle_dois), "ensemble and oracle DOIs must be disjoint"
    index = TrainAtlasIndex()
    s1 = step1(ens, oracle, oracle_space, index)
    s2 = step2(ens, oracle, oracle_space, index, n_candidates=args.n_candidates, n_select=args.n_select,
               seed=args.seed)
    report = {
        "meta": build_run_meta(
            data_files=[ROOT / "data" / "calisol" / "calisol23.csv"],
            sampling={"seed": args.seed},
            extra={"status": "cpu", "policy": "none (candidates are perturbed train records)"},
        ),
        "config": {
            "n_members": args.n_members,
            "n_estimators": args.n_estimators,
            "n_candidates": args.n_candidates,
            "n_select": args.n_select,
            "k_grid": list(K_GRID),
            "ensemble_fit_split": "train",
            "oracle_fit_split": "val",
            "eval_split": "test",
            "n_ensemble_dois": len(ens.fit_dois),
            "n_oracle_dois": len(oracle_dois),
        },
        "committed_references": COMMITTED,
        "step1": s1,
        "step2": s2,
    }
    report["criteria"] = criteria(s1, s2)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md = render_markdown(report)
    (out / "summary.md").write_text(md, encoding="utf-8")
    print(md, end="")
    return report


if __name__ == "__main__":
    main()
