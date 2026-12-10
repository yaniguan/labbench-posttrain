"""CALiSol LCB surrogate ensemble, held-out oracle, novelty and reward channel (#80)."""
from __future__ import annotations

import json
import random

import numpy as np
import pytest

from bioenvs.calisol import (
    TEST_DOIS,
    VAL_DOIS,
    CALiSolDesign,
    formulation_distance,
    load_clean_calisol_records,
    nearest_train_design_answer,
)
from bioenvs.calisol_surrogate import (
    CALiSolDesignLCB,
    FeatureSpace,
    GBMRegressor,
    TrainAtlasIndex,
    composition_key,
    design_answer,
    fit_ensemble,
    fit_oracle,
    vtf_features,
)

SMALL = {"n_estimators": 8, "max_depth": 3}


@pytest.fixture(scope="module")
def small_ensemble():
    return fit_ensemble(n_members=2, seed=0, gbm_kwargs=SMALL)


def test_gbm_fits_nonlinear_signal():
    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, size=(800, 3))
    y = np.sin(2 * X[:, 0]) + (X[:, 1] > 0.5) * 1.5 + 0.05 * rng.normal(size=800)
    m = GBMRegressor(n_estimators=120, max_depth=3, min_leaf=10, seed=0).fit(X, y)
    pred = m.predict(X)
    r2 = 1 - ((pred - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    assert r2 > 0.9
    # deterministic for a fixed seed
    again = GBMRegressor(n_estimators=120, max_depth=3, min_leaf=10, seed=0).fit(X, y).predict(X)
    assert np.allclose(pred, again)


def test_gbm_rejects_empty():
    with pytest.raises(ValueError):
        GBMRegressor().fit(np.zeros((0, 2)), np.zeros(0))


def test_vtf_features_shape_and_columns():
    recs = load_clean_calisol_records()[:5]
    space = FeatureSpace.from_records(load_clean_calisol_records())
    X = vtf_features(recs, space)
    assert X.shape == (5, len(space.names))
    salt_col = space.names.index(f"salt={recs[0]['salt']}")
    assert X[0, salt_col] == 1.0
    solv_cols = [i for i, n in enumerate(space.names) if n.startswith("solv=")]
    assert X[0, solv_cols].sum() == pytest.approx(1.0, abs=1e-4)


def test_ensemble_and_oracle_use_disjoint_splits(small_ensemble):
    assert small_ensemble.fit_dois.isdisjoint(VAL_DOIS | TEST_DOIS)
    _, _, oracle_dois = fit_oracle(seed=0, gbm_kwargs=SMALL)
    assert oracle_dois <= VAL_DOIS
    assert oracle_dois.isdisjoint(small_ensemble.fit_dois)
    val = [r for r in load_clean_calisol_records() if r["split"] == "val"][:10]
    with pytest.raises(ValueError):
        fit_ensemble(n_members=1, records=val, gbm_kwargs=SMALL)
    train = [r for r in load_clean_calisol_records() if r["split"] == "train"][:10]
    with pytest.raises(ValueError):
        fit_oracle(records=train, gbm_kwargs=SMALL)


def test_lcb_decreases_with_k(small_ensemble):
    recs = [r for r in load_clean_calisol_records() if r["split"] == "test"][:20]
    mu, sd = small_ensemble.mean_std(recs)
    assert (sd >= 0).all()
    assert np.allclose(small_ensemble.lcb(recs, 0.0), mu)
    assert (small_ensemble.lcb(recs, 2.0) <= small_ensemble.lcb(recs, 1.0) + 1e-12).all()


def test_vectorized_distance_matches_formulation_distance():
    train = [r for r in load_clean_calisol_records() if r["split"] == "train"]
    sub = random.Random(0).sample(train, 300)
    index = TrainAtlasIndex(train_records=sub)
    for q in [r for r in load_clean_calisol_records() if r["split"] == "test"][:15]:
        expect = min(formulation_distance(q["salt"], q["c"], q["solvents"], q["T_K"], r) for r in sub)
        got = index.nearest_distance(q["salt"], q["c"], q["solvents"], q["T_K"])
        assert got == pytest.approx(expect, abs=1e-9)
    # a train record is at distance 0 from itself
    r0 = sub[0]
    assert index.nearest_distance(r0["salt"], r0["c"], r0["solvents"], r0["T_K"]) == pytest.approx(0.0)


def test_composition_key_matches_atlas_records():
    for r in load_clean_calisol_records()[:200]:
        assert composition_key(r) == r["composition_key"]
    index = TrainAtlasIndex()
    r = load_clean_calisol_records()[0]
    assert index.in_atlas(r)
    novel = {**r, "c": round(float(r["c"]) + 0.123, 3)}
    assert not index.in_atlas(novel)


def test_lcb_reward_channel(small_ensemble):
    env = CALiSolDesignLCB(split="test", seed=0, ensemble=small_ensemble, lcb_k=1.0)
    s = env.sample(0)
    ans = design_answer(nearest_train_design_answer(s.info))
    r = env.score(s, ans)
    assert 0.0 <= r.components["reward/lcb"] <= 1.0
    assert "reward/support" in r.gdpo_channels() and "reward/lcb" in r.gdpo_channels()
    base = CALiSolDesign(split="test", seed=0).score(s, ans)
    assert r.value == pytest.approx(0.5 * base.value + 0.5 * r.components["reward/lcb"])
    no_support = CALiSolDesignLCB(split="test", seed=0, ensemble=small_ensemble, keep_support=False)
    r2 = no_support.score(s, ans)
    assert "reward/support" not in r2.components
    bad = env.score(s, "[ANSWER_START]not json[ANSWER_END]")
    assert bad.value == 0.0 and bad.components["reward/lcb"] == 0.0
    # not registered: make_env keeps the same set of environments
    from bioenvs import REGISTRY

    assert "calisol_design_lcb" not in REGISTRY


def test_script_small_run_writes_report(tmp_path):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "posttrain" / "calisol_lcb_oracle.py"
    spec = importlib.util.spec_from_file_location("calisol_lcb_oracle", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    report = mod.main([
        "--n-members", "2", "--n-estimators", "5", "--n-candidates", "40", "--n-select", "8",
        "--output-dir", str(tmp_path),
    ])
    saved = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert saved["config"]["oracle_fit_split"] == "val"
    arms = report["step2"]["arms"]
    assert {"lcb_k0", "lcb_k1", "lcb_k2_top1", "nearest_train_record", "best_constant_train"} <= set(arms)
    assert arms["nearest_train_record"]["fraction_absent_from_atlas"] == 0.0
    # the committed lookup baselines are reproduced by the same env
    assert arms["nearest_train_record"]["calisol_design_reward_mean"] == pytest.approx(0.0860, abs=1e-4)
    assert arms["best_constant_train"]["calisol_design_reward_mean"] == pytest.approx(0.0699, abs=1e-4)
    assert set(report["step1"]["distance_bins"]) == {"near", "mid", "far", "very_far"}
    assert (tmp_path / "summary.md").exists()
