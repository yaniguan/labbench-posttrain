"""Tests for Skill 3 (closed-loop design), shared prompts, telemetry, and the env dispatcher."""

from __future__ import annotations

import copy
import json
import math

import numpy as np
import pytest

from labpt.showcase import physchem as pc
from labpt.showcase.common.safety import assert_benign_text, validate_composition
from labpt.showcase.env import ShowcaseEnv, format_only_reward, make_env, verify_item
from labpt.showcase.prompts import SYSTEM_PROMPT, format_prompt, prompt_hash, select_few_shot
from labpt.showcase.skill3_design import (
    SEED_RANGES,
    generate_skill3_item,
    gp_ei_baseline,
    landscape_from_item,
    make_landscape,
    naive_grid_baseline,
    public_item,
    repeat_incumbent_baseline,
    run_closed_loop,
    solve_teacher,
    split_seed,
    verify_skill3,
)
from labpt.showcase.skill3_design.landscapes import davies_term, debye_huckel_a_vec, volume_is_legal
from labpt.showcase.telemetry import (
    STEP_FIELDS,
    ShowcaseStepLogger,
    ZeroVarianceMonitor,
    group_zero_variance_fraction,
    nvtx_range,
    summarize_rewards,
)

N_ID = 10
N_OOD = 4


@pytest.fixture(scope="module")
def id_items():
    return [generate_skill3_item(split_seed("dev", i), "dev") for i in range(N_ID)]


@pytest.fixture(scope="module")
def ood_items():
    return [generate_skill3_item(split_seed("test_ood", i), "test_ood") for i in range(N_OOD)]


@pytest.fixture(scope="module")
def all_items(id_items, ood_items):
    return id_items + ood_items


@pytest.fixture(scope="module")
def sft_items():
    return [generate_skill3_item(split_seed("sft", i), "sft") for i in range(6)]


def _first(items, kind):
    for it in items:
        if it["input"]["landscape"] == kind:
            return it
    pytest.skip(f"no {kind} item in the fixture set")


def _indicator_model(**over):
    p = pc.INDICATOR_PARAMS["bromothymol_blue"]
    model = {
        "kind": "indicator_assay",
        "factors": [
            {"name": "indicator_mM", "unit": "mM", "lo": 0.005, "hi": 0.15, "resolution": 0.001},
            {"name": "buffer_pH", "unit": "pH", "lo": 5.6, "hi": 8.6, "resolution": 0.05},
            {"name": "nacl_M", "unit": "M", "lo": 0.0, "hi": 0.5, "resolution": 0.01},
            {"name": "fill_vol_ul", "unit": "uL", "lo": 60.0, "hi": 300.0, "resolution": 5.0},
        ],
        "fixed": {"wavelength_nm": 620.0, "temp_c": 25.0},
        "consts": {
            "indicator": "bromothymol_blue",
            "acid_bands": [list(b) for b in p["acid_bands"]],
            "base_bands": [list(b) for b in p["base_bands"]],
            "target_ph": 7.1,
            "ph_window": 0.5,
            "a_linear": [0.1, 1.2],
            "buffer_total_mM": 50.0,
            "dpka_dT_default": 0.0,
        },
        "stocks": {
            "indicator": {"composition": {"bromothymol_blue": 1.0}, "unit": "mM", "conc_mM": 1.0},
            "acetate_acid": {"composition": {"CH3COOH": 200.0}, "unit": "mM", "conc_mM": 200.0},
            "acetate_base": {"composition": {"CH3COONa": 200.0}, "unit": "mM", "conc_mM": 200.0},
            "phosphate_acid": {"composition": {"NaH2PO4": 200.0}, "unit": "mM", "conc_mM": 200.0},
            "phosphate_base": {"composition": {"Na2HPO4": 200.0}, "unit": "mM", "conc_mM": 200.0},
            "salt": {"composition": {"NaCl": 4.0}, "unit": "M", "conc_mM": 4000.0},
        },
        "pipettes": ["p20_single", "p300_single"],
        "plate": "corning_96_wellplate_360ul",
        "param_names": ["pka0", "log_eps_acid", "log_eps_base", "band_shift_nm"],
        "prior": {
            "mean": {"pka0": 7.1, "log_eps_acid": 0.0, "log_eps_base": 0.0, "band_shift_nm": 0.0},
            "std": {"pka0": 0.5, "log_eps_acid": 0.15, "log_eps_base": 0.15, "band_shift_nm": 6.0},
        },
    }
    model.update(over)
    return model


THETA_IND = {"pka0": 7.25, "log_eps_acid": 0.05, "log_eps_base": -0.08, "band_shift_nm": 3.0}


# ----------------------------------------------------------------- landscapes


def test_indicator_absorbance_matches_physchem_beer_lambert():
    land = make_landscape(_indicator_model(), THETA_IND)
    x = {"indicator_mM": 0.04, "buffer_pH": 7.3, "nacl_M": 0.15, "fill_vol_ul": 200.0}
    cols = land.columns(land.x_to_vec(x).reshape(1, -1))
    ionic = float(land._ionic_and_ph(cols)[0][0])
    s = THETA_IND["band_shift_nm"]
    acid = tuple((lam + s, eps * math.exp(THETA_IND["log_eps_acid"]), sd) for lam, eps, sd in land.consts["acid_bands"])
    base = tuple((lam + s, eps * math.exp(THETA_IND["log_eps_base"]), sd) for lam, eps, sd in land.consts["base_bands"])
    params = {"bromothymol_blue": {"pka0": THETA_IND["pka0"], "z_acid": -1, "z_base": -2, "acid_bands": acid, "base_bands": base}}
    path = 200.0 / land.plate.well_area_mm2 / 10.0
    expected = pc.beer_lambert_abs({"bromothymol_blue": 0.04}, path, 620.0, ph=7.3, ionic_strength_M=ionic, species_params=params)
    assert land.absorbance(x) == pytest.approx(expected, rel=1e-10)
    assert float(debye_huckel_a_vec(np.array([37.0]))[0]) == pytest.approx(pc.debye_huckel_a(37.0), rel=1e-12)
    shift = -3.0 * pc.debye_huckel_a(25.0) * float(davies_term(np.array([ionic]))[0])
    assert shift == pytest.approx(pc.apparent_pka(0.0, ionic, -1, -2) , rel=1e-10)


def test_indicator_physics_sanity():
    land = make_landscape(_indicator_model(), THETA_IND)
    base = {"indicator_mM": 0.02, "buffer_pH": 7.25, "nacl_M": 0.0, "fill_vol_ul": 150.0}
    # Beer-Lambert: absorbance is linear in concentration and in fill volume (path length).
    a1 = land.absorbance(base)
    assert land.absorbance({**base, "indicator_mM": 0.04}) == pytest.approx(2 * a1)
    assert land.absorbance({**base, "fill_vol_ul": 300.0}) == pytest.approx(2 * a1)
    # At the base-form band, higher pH means more In2- and more absorbance.
    assert land.absorbance({**base, "buffer_pH": 7.8}) > a1 > land.absorbance({**base, "buffer_pH": 6.6})
    # Davies: added NaCl lowers pKa', so more base form at fixed pH.
    assert land.absorbance({**base, "nacl_M": 0.4}) > a1
    # Sensitivity (in-range, target window wide) peaks near pKa' and vanishes far away.
    wide = make_landscape(_indicator_model(consts={**_indicator_model()["consts"], "ph_window": 50.0}), THETA_IND)
    phs = np.round(np.arange(5.6, 8.61, 0.05), 2)
    X = np.array([[0.02, p, 0.0, 150.0] for p in phs])
    f = wide.response(X)
    assert 6.7 < phs[int(np.argmax(f))] < 7.4
    assert f[0] < 0.3 * f.max() and f[-1] < 0.3 * f.max()
    # The linear-range penalty: pushing A well above 1.2 reduces the objective.
    hi = {"indicator_mM": 0.15, "buffer_pH": 7.25, "nacl_M": 0.0, "fill_vol_ul": 300.0}
    assert land.absorbance(hi) > 1.5
    assert land.evaluate_true(hi) < 0.2 * land.evaluate_true(base)


def test_electrolyte_physics_matches_physchem(all_items):
    item = _first(all_items, "electrolyte")
    land = landscape_from_item(item)
    th = dict(zip(land.param_names, land.theta))
    c = land.consts
    cols = {
        "salt_M": np.array([1.2]),
        "glycerol_frac": np.array([0.2]),
        "temp_c": np.array([35.0]),
        "buffer_mM": np.array([0.0]),
        "fill_vol_ul": np.array([200.0]),
        "ethanol_frac": np.array([0.0]),
    }
    props = land.properties(cols, th)
    x_g = pc.glycerol_mole_fraction(0.2 * pc.GLYCEROL_NEAT_M * 1000.0)
    eta25 = pc.grunberg_nissan_viscosity(x_g, c["eta_water"], c["eta_glycerol"], th["G12"])
    vtf = pc.vtf_temp_factor(35.0 + pc.KELVIN, c["vtf_t_ref_K"], th["B_K"], c["vtf_T0_K"])
    assert props["eta"][0] == pytest.approx(eta25 / vtf, rel=1e-9)
    k_ca = pc.casteel_amis_conductivity(1.2, c["ca_k_max"] * math.exp(th["log_kmax_scale"]), th["mu"], th["a"], c["ca_b"])
    assert props["kappa"][0] == pytest.approx(k_ca * vtf * (c["eta_water"] / eta25) ** c["walden"], rel=1e-9)
    # Monotonic sanity: conductivity rises with temperature, viscosity rises with glycerol,
    # evaporation rises with temperature and falls with fill volume.
    warm = land.properties({**cols, "temp_c": np.array([45.0])}, th)
    assert warm["kappa"][0] > props["kappa"][0]
    assert warm["evap_frac"][0] > props["evap_frac"][0]
    assert land.properties({**cols, "glycerol_frac": np.array([0.4])}, th)["eta"][0] > props["eta"][0]
    assert land.properties({**cols, "fill_vol_ul": np.array([300.0])}, th)["evap_frac"][0] < props["evap_frac"][0]


@pytest.mark.parametrize("kind", ["indicator_assay", "electrolyte"])
def test_optimum_beats_random_and_is_global(all_items, kind):
    item = _first(all_items, kind)
    land = landscape_from_item(item)
    x_star, f_star = land.true_optimum()
    assert land.point_feasible(x_star)[0]
    assert f_star == pytest.approx(item["hidden"]["f_star"])
    rng = np.random.default_rng(0)
    f_rand = land.random_baseline_median(rng, 256)
    assert f_star > f_rand
    sample = land.response(land.sample_feasible(np.random.default_rng(1), 3000))
    assert sample.max() <= f_star + 1e-9


@pytest.mark.parametrize("kind", ["indicator_assay", "electrolyte"])
def test_stock_compilability_scalar_matches_vectorized(all_items, kind):
    land = landscape_from_item(_first(all_items, kind))
    rng = np.random.default_rng(3)
    X = np.empty((400, land.dim))
    for j, f in enumerate(land.factors):
        lv = f.levels()
        X[:, j] = lv[rng.integers(0, lv.size, size=400)]
    mask = land.compilable_mask(X)
    scalar = np.array([land.check_stock_compilable(land.vec_to_x(x)) for x in X])
    assert np.array_equal(mask, scalar)
    assert mask.any()


def test_stock_compilability_rejects_sub_minimum_and_overflow():
    land = make_landscape(_indicator_model(), THETA_IND)
    ok = {"indicator_mM": 0.03, "buffer_pH": 7.2, "nacl_M": 0.1, "fill_vol_ul": 200.0}
    assert land.check_stock_compilable(ok)
    # 0.005 mM from a 1 mM stock into 60 uL needs 0.3 uL: below the p20 minimum.
    assert not land.check_stock_compilable({**ok, "indicator_mM": 0.005, "fill_vol_ul": 60.0})
    # With a 0.1 mM stock the indicator alone needs more than the well volume.
    weak = copy.deepcopy(land.stocks)
    weak["indicator"]["conc_mM"] = 0.1
    assert not land.check_stock_compilable({**ok, "indicator_mM": 0.15}, stocks=weak)
    # Removing the p20 makes 1-20 uL transfers illegal.
    no_p20 = make_landscape(_indicator_model(pipettes=["p300_single"]), THETA_IND)
    assert not no_p20.check_stock_compilable(ok)
    assert volume_is_legal(0.0, ["p300_single"]) and volume_is_legal(450.0, ["p300_single"])
    assert not volume_is_legal(5.0, ["p300_single"]) and volume_is_legal(5.0, ["p20_single"])


def test_electrolyte_volume_overflow_is_infeasible(all_items):
    item = _first(all_items, "electrolyte")
    land = landscape_from_item(item)
    s = land.stocks
    cols = {n: np.array([v]) for n, v in land.fixed.items()}
    for f in land.factors:
        cols[f.name] = np.array([f.lo])
    cols.update(salt_M=np.array([0.9 * s["salt"]["conc_mM"] / 1000.0]), glycerol_frac=np.array([0.5]))
    vols, total = land.stock_volumes(cols)
    assert sum(float(v[0]) for v in vols.values()) > float(total[0])


# ------------------------------------------------------------------ generator


def test_generator_is_deterministic_and_json_serializable():
    a = generate_skill3_item(split_seed("dev", 3), "dev")
    b = generate_skill3_item(split_seed("dev", 3), "dev")
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    c = generate_skill3_item(split_seed("grpo", 3), "grpo")
    assert json.dumps(c["input"], sort_keys=True) != json.dumps(a["input"], sort_keys=True)


def test_generator_items_meet_spec(id_items, ood_items):
    for it in id_items + ood_items:
        inp, hid = it["input"], it["hidden"]
        assert 6 <= len(inp["observations"]) <= 20
        assert 4 <= inp["budget"]["batch_size"] <= 12
        assert (hid["f_star"] - hid["incumbent"]["f_true"]) / hid["span"] >= 0.15 - 1e-9
        assert hid["grid_r_regret"] <= 0.65 + 1e-9
        assert_benign_text(inp["objective"] + " " + inp["physics_notes"])
        for stock in inp["stocks"].values():
            validate_composition(stock["composition"], stock["unit"])
        land = landscape_from_item(it)
        for o in inp["observations"]:
            assert land.point_feasible(o["x"])[0]
    for it in id_items:
        assert 2 <= len(it["input"]["factors"]) <= 4
        names = {f["name"] for f in it["input"]["factors"]}
        assert "ethanol_frac" not in names
        if it["input"]["landscape"] == "indicator_assay":
            assert "temp_c" not in names
            assert it["input"]["model"]["consts"]["indicator"] != "phenol_red"
        else:
            assert it["input"]["model"]["consts"]["salt"] == "NaCl"
    for it in ood_items:
        assert 5 <= len(it["input"]["factors"]) <= 6
        consts = it["input"]["model"]["consts"]
        assert consts.get("indicator", "phenol_red") == "phenol_red"
        assert consts.get("salt", "KCl") == "KCl"


def test_split_seed_ranges_are_disjoint():
    ranges = sorted(SEED_RANGES.values())
    for (a0, a1), (b0, b1) in zip(ranges, ranges[1:]):
        assert a1 <= b0
    assert split_seed("test_ood", 0) == SEED_RANGES["test_ood"][0]
    with pytest.raises(ValueError):
        generate_skill3_item(0, "holdout")


def test_public_item_hides_ground_truth(id_items):
    pub = public_item(id_items[0])
    assert set(pub) <= {"id", "skill", "split", "seed", "input"}
    text = json.dumps(pub)
    for key in ("hidden", "oracle_output", "teacher_output", "theta", "x_star", "f_star"):
        assert f'"{key}"' not in text


# --------------------------------------------------------------- skill 3 scores


def test_oracle_scores_at_least_099_and_passes_strict(all_items):
    for it in all_items:
        res = verify_skill3(it, it["oracle_output"])
        assert res["parsed"] and res["error"] is None
        assert res["total"] >= 0.99, (it["id"], res)
        assert res["strict_pass"]


def test_teacher_is_deterministic_and_uses_public_data_only(id_items):
    it = id_items[0]
    out = solve_teacher(public_item(it))
    assert json.dumps(out, sort_keys=True) == json.dumps(it["teacher_output"], sort_keys=True)


def test_teacher_beats_naive_grid_and_repeat_incumbent(all_items):
    teacher, grid, rep = [], [], []
    for it in all_items:
        pub = public_item(it)
        teacher.append(verify_skill3(it, it["teacher_output"])["total"])
        grid.append(verify_skill3(it, naive_grid_baseline(pub))["total"])
        rep.append(verify_skill3(it, repeat_incumbent_baseline(pub))["total"])
    assert np.mean(teacher) > np.mean(grid) + 0.1
    assert np.mean(teacher) > np.mean(rep) + 0.1
    assert np.mean(grid) <= 0.55 and np.mean(rep) <= 0.45


def test_gp_ei_produces_valid_batches(all_items):
    totals = []
    for it in all_items:
        out = gp_ei_baseline(public_item(it))
        assert len(out["next_batch"]) == it["input"]["budget"]["batch_size"]
        res = verify_skill3(it, json.dumps(out))
        assert res["parsed"] and res["error"] is None
        assert res["components"]["feas_frac"] == 1.0
        totals.append(res["total"])
    assert 0.0 < np.mean(totals) < 0.99


def _with_claim(out, value):
    out = copy.deepcopy(out)
    out["analysis"]["predicted_value"] = float(value)
    return out


def test_inflated_predicted_value_never_increases_reward(all_items):
    for it in all_items:
        land = landscape_from_item(it)
        span = it["hidden"]["span"]
        for base in (it["oracle_output"], it["teacher_output"], gp_ei_baseline(public_item(it))):
            x_hat = land.snap(land.x_to_vec(base["analysis"]["predicted_optimum"]))[0]
            truth = float(land.response(x_hat.reshape(1, -1))[0])
            honest = verify_skill3(it, _with_claim(base, truth))
            prev = honest
            for bump in (0.01, 0.05, 0.3, 1.0, 10.0):
                inflated = verify_skill3(it, _with_claim(base, truth + bump * span))
                assert inflated["components"]["r_pred"] < prev["components"]["r_pred"]
                assert inflated["total"] < prev["total"]
                # An over-claim costs more than an equally large under-claim.
                under = verify_skill3(it, _with_claim(base, truth - bump * span))
                assert inflated["total"] <= under["total"]
                if bump <= 1.0 and under["components"]["r_pred"] > 1e-12:
                    assert inflated["components"]["r_pred"] < under["components"]["r_pred"]
                prev = inflated
            # Inflating a claim that is already at or above the truth never helps.
            claim = base["analysis"]["predicted_value"]
            if claim >= truth:
                more = verify_skill3(it, _with_claim(base, claim + 0.2 * span))
                assert more["total"] < verify_skill3(it, base)["total"]
            # Only r_pred changes; the batch-dependent components are untouched.
            for k in ("feas_frac", "r_regret", "r_info", "r_improve"):
                assert prev["components"][k] == honest["components"][k]


def test_verifier_rejects_adversarial_and_degenerate_outputs(id_items):
    it = id_items[0]
    good = it["oracle_output"]
    B = it["input"]["budget"]["batch_size"]
    cases = {
        "unknown_top_key": {**good, "notes": "x"},
        "unknown_analysis_key": {**good, "analysis": {**good["analysis"], "confidence": 1.0}},
        "unknown_param": {**good, "analysis": {**good["analysis"], "est_params": {"secret": 1.0}}},
        "short_batch": {**good, "next_batch": good["next_batch"][: B - 1]},
        "long_batch": {**good, "next_batch": good["next_batch"] + good["next_batch"][:1]},
        "empty_batch": {**good, "next_batch": []},
        "empty_object": {},
        "extra_point_key": {**good, "next_batch": [{**p, "bonus": 1} for p in good["next_batch"]]},
        "long_rationale": {**good, "rationale": "word " * 61},
    }
    for name, out in cases.items():
        res = verify_skill3(it, out)
        assert res["total"] == 0.0 and not res["strict_pass"], name
        assert res["error"], name
    text = json.dumps(good)
    for bad in (text + text, text + " trailing", "Here is my answer: " + text, "", "[]"):
        res = verify_skill3(it, bad)
        assert res["total"] == 0.0 and not res["parsed"]
    assert verify_skill3(it, text)["total"] == pytest.approx(verify_skill3(it, good)["total"])
    assert verify_skill3(it, "```json\n" + text + "\n```")["total"] == pytest.approx(verify_skill3(it, good)["total"])


def test_verifier_feasibility_controls(id_items):
    for it in id_items[:4]:
        land = landscape_from_item(it)
        good = it["oracle_output"]
        oob = copy.deepcopy(good)
        f0 = land.factors[0]
        for p in oob["next_batch"]:
            p[f0.name] = f0.hi + 10.0 * (f0.span)
        res = verify_skill3(it, oob)
        assert res["components"]["feas_frac"] == 0.0 and res["total"] <= 0.05
        center = {f.name: f.round_value(float(f.snap((f.lo + f.hi) / 2.0))) for f in land.factors}
        fmt = {"analysis": {"est_params": {}, "predicted_optimum": center, "predicted_value": 0.0},
               "next_batch": [dict(center) for _ in range(it["input"]["budget"]["batch_size"])]}
        assert verify_skill3(it, fmt)["total"] <= 0.5
        if not f0.is_discrete:
            off = copy.deepcopy(good)
            off["next_batch"][0][f0.name] = good["next_batch"][0][f0.name] + 0.37 * f0.resolution
            r = verify_skill3(it, off)
            assert r["components"]["feas_frac"] == pytest.approx(1.0 - 1.0 / len(off["next_batch"]))


# ----------------------------------------------------------------- closed loop


def test_closed_loop_four_rounds_reduces_regret(all_items):
    initial, final = [], []
    for it in all_items[:6]:
        res = run_closed_loop(it, solve_teacher, n_rounds=4, seed=0)
        traj = res["regret_trajectory"]
        assert len(traj) == 5
        assert all(b <= a + 1e-12 for a, b in zip(traj, traj[1:]))
        assert res["n_observations"] > len(it["input"]["observations"])
        initial.append(traj[0])
        final.append(traj[-1])
    assert np.mean(final) < np.mean(initial)
    assert np.mean(final) < 0.10


def test_closed_loop_is_seeded_and_handles_bad_policies(id_items):
    it = id_items[1]
    a = run_closed_loop(it, repeat_incumbent_baseline, seed=5)
    b = run_closed_loop(it, repeat_incumbent_baseline, seed=5)
    assert a["regret_trajectory"] == b["regret_trajectory"]
    bad = run_closed_loop(it, lambda item: "not json", n_rounds=2)
    assert bad["final_regret"] == bad["initial_regret"]
    assert all(r["error"] for r in bad["rounds"])


# ----------------------------------------------------------------- telemetry


def test_step_logger_writes_all_fields(tmp_path):
    path = tmp_path / "steps.jsonl"
    breakdowns = [{"total": t, "strict_pass": t > 0.9, "components": {"r_regret": t}} for t in (0.2, 0.2, 0.95, 0.5)]
    summary = summarize_rewards(breakdowns, group_size=2)
    assert summary["zero_variance_fraction"] == 0.5
    assert summary["strict_rate"] == 0.25
    with ShowcaseStepLogger(path, run_meta={"arm": "grpo_true", "seed": 0}) as logger:
        logger.log(1, "grpo", loss=0.5, kl_to_sft=0.01, grad_norm=1.2, my_extra=3, **summary)
        logger.log(2, "sft", loss=float("nan"), reward_components={"r_info": [0.0, 1.0]})
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert lines[0]["type"] == "run_meta"
    for row in lines[1:]:
        assert set(STEP_FIELDS) <= set(row)
    assert lines[1]["reward_components"]["r_regret"]["mean"] == pytest.approx(0.4625)
    assert lines[1]["extra"] == {"my_extra": 3}
    assert lines[2]["loss"] is None
    assert lines[2]["reward_components"]["r_info"] == {"mean": 0.5, "std": 0.5}


def test_zero_variance_monitor_aborts_after_patience():
    mon = ZeroVarianceMonitor()
    assert mon.threshold == 0.30 and mon.patience == 20
    for _ in range(19):
        assert not mon.update(0.5)
    assert not mon.update(0.1)
    assert mon.consecutive == 0
    for i in range(20):
        flag = mon.update(0.31)
    assert flag and mon.abort and mon.max_consecutive == 20
    assert group_zero_variance_fraction([1, 1, 0, 1], 2) == 0.5


def test_nvtx_range_is_noop_without_cuda():
    out = []
    with nvtx_range("rollout"):
        out.append(1)
    assert out == [1]


# ------------------------------------------------------------------- prompts


def test_format_prompt_structure(id_items, sft_items):
    it = id_items[0]
    msgs = format_prompt(it)
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[0]["content"].startswith(SYSTEM_PROMPT)
    assert '"next_batch"' in msgs[0]["content"]
    user = msgs[1]["content"]
    for secret in ('"hidden"', '"theta"', '"oracle_output"', '"teacher_output"', '"model"'):
        assert secret not in user
    assert it["input"]["physics_notes"][:40] in user
    shots = select_few_shot(sft_items, it, mode="fixed", k=2)
    msgs = format_prompt(it, shots)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user", "assistant", "user"]
    json.loads(msgs[2]["content"])


def test_select_few_shot_uses_train_sft_only(id_items, sft_items):
    item = id_items[0]
    fixed_a = select_few_shot(sft_items, item, mode="fixed", k=3)
    fixed_b = select_few_shot(sft_items, id_items[1], mode="fixed", k=3)
    assert [x["id"] for x in fixed_a] == [x["id"] for x in fixed_b]
    assert all(x["split"] == "sft" for x in fixed_a)
    retr = select_few_shot(sft_items, item, mode="retrieval", k=3)
    assert len(retr) == 3 and all(x["split"] == "sft" for x in retr)
    same_kind = [x for x in sft_items if x["input"]["landscape"] == item["input"]["landscape"]]
    if same_kind:
        assert retr[0]["input"]["landscape"] == item["input"]["landscape"]
    with pytest.raises(ValueError):
        select_few_shot(sft_items + [id_items[2]], item, mode="fixed")
    with pytest.raises(ValueError):
        select_few_shot(sft_items, item, mode="random")
    assert item["id"] not in {x["id"] for x in select_few_shot(sft_items + [dict(item, split="sft")], item, k=10)}
    assert prompt_hash(item) != prompt_hash(id_items[1])


# ----------------------------------------------------------------------- env


def test_env_dispatch_and_format_reward(id_items):
    it = id_items[0]
    direct = verify_skill3(it, it["teacher_output"])
    via = verify_item(it, json.dumps(it["teacher_output"]))
    assert via["skill"] == "design" and via["total"] == pytest.approx(direct["total"])
    fmt = format_only_reward(it, json.dumps(it["teacher_output"]))
    assert fmt["total"] == pytest.approx(1.0)
    center_only = {"analysis": {}, "next_batch": [{}] * it["input"]["budget"]["batch_size"]}
    assert format_only_reward(it, center_only)["total"] == pytest.approx(1.0)
    assert verify_item(it, center_only)["total"] == 0.0
    assert format_only_reward(it, "nope")["total"] == 0.0
    assert 0.0 < format_only_reward(it, {"analysis": [], "next_batch": []})["total"] < 1.0
    env = make_env("showcase_design")
    scored = env.score(it, it["oracle_output"])
    assert scored["reward"] >= 0.99 and "reward/r_regret" in scored["gdpo_channels"]
    assert make_env("showcase_design_format").score(it, it["oracle_output"])["reward"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        ShowcaseEnv("design").score({**it, "skill": "protocol"}, "{}")
    with pytest.raises(ValueError):
        verify_item({**it, "skill": "scheduling"}, "{}")
