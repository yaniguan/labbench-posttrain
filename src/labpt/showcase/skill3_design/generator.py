"""Deterministic scenario generator for Skill 3 (closed-loop experiment design).

``generate_skill3_item(seed, split)`` samples a landscape family, its active
factors, hidden physical constants, stocks, a heteroscedastic noise model,
and 6-20 initial noisy observations. A scenario is kept only if it has
headroom (ceiling filter):

- the incumbent (best observed point) has normalized regret >= 0.15, and
- the naive Latin-hypercube baseline reaches ``r_regret <= 0.65``.

ID splits use 2-4 factors, NaCl electrolytes, and the bromocresol green /
bromothymol blue indicators. ``test_ood`` uses 5-6 factors, a pKa shifted
0.6-1.0 units beyond the training range, a +15 K temperature range, and the
unseen phenol red / KCl chemistries.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .. import physchem as pc
from ..common.safety import assert_benign_text, validate_composition
from ..labware import get_labware
from .baselines import naive_grid_baseline
from .landscapes import (
    ELECTROLYTE_POOL,
    INDICATOR_POOL,
    WAVELENGTH_CHOICES,
    Landscape,
    make_landscape,
)
from .teacher import public_item, solve_teacher
from .verifier import info_gain, normalized_regret, random_batch_reference

SPLITS = ("sft", "grpo", "dev", "test_id", "test_ood")
SPLIT_ALIASES = {"train_sft": "sft", "train_grpo": "grpo"}
SEED_RANGES: dict[str, tuple[int, int]] = {
    "sft": (0, 1_000_000),
    "grpo": (1_000_000, 2_000_000),
    "dev": (2_000_000, 3_000_000),
    "test_id": (3_000_000, 4_000_000),
    "test_ood": (4_000_000, 5_000_000),
}
SKILL3_CODE = 3
MIN_INCUMBENT_REGRET = 0.15
MAX_GRID_R_REGRET = 0.65
MAX_ATTEMPTS = 80
PLATE = "corning_96_wellplate_360ul"
DEFAULT_PIPETTES = ["p20_single", "p300_single"]
ID_INDICATORS = ("bromocresol_green", "bromothymol_blue")
OOD_INDICATORS = ("phenol_red",)


def canonical_split(split: str) -> str:
    s = SPLIT_ALIASES.get(split, split)
    if s not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    return s


def split_seed(split: str, index: int) -> int:
    """Seed of the ``index``-th item of ``split`` inside its disjoint seed range."""
    lo, hi = SEED_RANGES[canonical_split(split)]
    if not 0 <= index < hi - lo:
        raise ValueError(f"index {index} outside the seed range of split {split!r}")
    return lo + index


def _u(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(rng.uniform(lo, hi))


def _grid(v: float, res: float) -> float:
    return float(round(round(v / res) * res, 6))


def _choose_active(rng: np.random.Generator, pool: tuple[str, ...], ood: bool, ood_only: str, ood_required: tuple[str, ...]) -> list[str]:
    base = [f for f in pool if f != ood_only]
    if not ood:
        k = int(rng.integers(2, 5))
        chosen = set(rng.choice(base, size=k, replace=False).tolist())
    else:
        k = int(rng.integers(5, 7))
        chosen = set(ood_required)
        rest = [f for f in pool if f not in chosen]
        chosen |= set(rng.choice(rest, size=k - len(chosen), replace=False).tolist())
    return [f for f in pool if f in chosen]


def _stock(species: dict[str, float], unit: str, **extra: float) -> dict[str, Any]:
    validate_composition(species, unit)
    return {"composition": species, "unit": unit, **extra}


# --------------------------------------------------------------- indicator assay


def _indicator_scenario(rng: np.random.Generator, ood: bool) -> tuple[dict, dict]:
    ind = str(rng.choice(OOD_INDICATORS if ood else ID_INDICATORS))
    p = pc.INDICATOR_PARAMS[ind]
    lit = float(p["pka0"])
    shift = float(rng.choice([-1.0, 1.0])) * _u(rng, 0.6, 1.0) if ood else _u(rng, -0.3, 0.3)
    target = _grid(min(max(lit + _u(rng, -0.8, 0.8), 3.6), 9.0), 0.05)
    active = _choose_active(rng, INDICATOR_POOL, ood, "temp_c", ("temp_c",))
    ph_lo, ph_hi = max(3.0, target - 1.5), min(10.0, target + 1.5)
    base_peak = p["base_bands"][0][0]
    pool_defs = {
        "indicator_mM": {"name": "indicator_mM", "unit": "mM", "lo": 0.005, "hi": 0.15, "resolution": 0.001},
        "buffer_pH": {"name": "buffer_pH", "unit": "pH", "lo": _grid(ph_lo, 0.05), "hi": _grid(ph_hi, 0.05), "resolution": 0.05},
        "nacl_M": {"name": "nacl_M", "unit": "M", "lo": 0.0, "hi": 0.5, "resolution": 0.01},
        "fill_vol_ul": {"name": "fill_vol_ul", "unit": "uL", "lo": 60.0, "hi": 300.0, "resolution": 5.0},
        "wavelength_nm": {"name": "wavelength_nm", "unit": "nm", "lo": WAVELENGTH_CHOICES[0], "hi": WAVELENGTH_CHOICES[-1], "choices": list(WAVELENGTH_CHOICES)},
        "temp_c": {"name": "temp_c", "unit": "C", "lo": 20.0, "hi": 50.0, "resolution": 1.0},
    }
    defaults = {
        "indicator_mM": 0.03,
        "buffer_pH": target,
        "nacl_M": 0.05,
        "fill_vol_ul": 150.0,
        "wavelength_nm": float(min(WAVELENGTH_CHOICES, key=lambda w: abs(w - base_peak))),
        "temp_c": 25.0,
    }
    param_names = ["pka0", "log_eps_acid", "log_eps_base", "band_shift_nm"]
    theta = {
        "pka0": lit + shift,
        "log_eps_acid": _u(rng, -0.15, 0.15),
        "log_eps_base": _u(rng, -0.15, 0.15),
        "band_shift_nm": _u(rng, -6.0, 6.0),
    }
    prior_mean = {"pka0": lit, "log_eps_acid": 0.0, "log_eps_base": 0.0, "band_shift_nm": 0.0}
    prior_std = {"pka0": 0.5, "log_eps_acid": 0.15, "log_eps_base": 0.15, "band_shift_nm": 6.0}
    if "temp_c" in active:
        param_names.append("dpka_dT")
        theta["dpka_dT"] = _u(rng, -0.012, 0.004)
        prior_mean["dpka_dT"] = -0.004
        prior_std["dpka_dT"] = 0.008
    ind_mM = float(rng.choice([0.5, 1.0, 2.0]))
    salt_M = float(rng.choice([2.0, 4.0]))
    stocks = {
        "indicator": _stock({ind: ind_mM}, "mM", conc_mM=ind_mM),
        "acetate_acid": _stock({"CH3COOH": 200.0}, "mM", conc_mM=200.0),
        "acetate_base": _stock({"CH3COONa": 200.0}, "mM", conc_mM=200.0),
        "phosphate_acid": _stock({"NaH2PO4": 200.0}, "mM", conc_mM=200.0),
        "phosphate_base": _stock({"Na2HPO4": 200.0}, "mM", conc_mM=200.0),
        "salt": _stock({"NaCl": salt_M}, "M", conc_mM=salt_M * 1000.0),
    }
    consts = {
        "indicator": ind,
        "acid_bands": [list(b) for b in p["acid_bands"]],
        "base_bands": [list(b) for b in p["base_bands"]],
        "target_ph": target,
        "ph_window": round(_u(rng, 0.3, 0.6), 3),
        "a_linear": [0.1, 1.2],
        "buffer_total_mM": 50.0,
        "dpka_dT_default": 0.0,
    }
    model = {
        "kind": "indicator_assay",
        "factors": [pool_defs[n] for n in active],
        "fixed": {n: defaults[n] for n in INDICATOR_POOL if n not in active},
        "consts": consts,
        "stocks": stocks,
        "pipettes": list(DEFAULT_PIPETTES),
        "plate": PLATE,
        "param_names": param_names,
        "prior": {"mean": prior_mean, "std": prior_std},
    }
    return model, theta


def _indicator_notes(model: dict) -> tuple[str, str]:
    c = model["consts"]
    acid, base = c["acid_bands"][0], c["base_bands"][0]
    area = get_labware(model["plate"]).well_area_mm2
    objective = (
        f"Maximize the pH sensitivity |dA/dpH| of a {c['indicator'].replace('_', ' ')} absorbance assay at the operating "
        f"buffer pH, weighted by exp(-0.5((pH-{c['target_ph']})/{c['ph_window']})^2), while keeping the absorbance A in the "
        f"linear range [{c['a_linear'][0]}, {c['a_linear'][1]}] (smooth penalty outside)."
    )
    notes = (
        f"Indicator HIn-/In2- with literature pKa0 {model['prior']['mean']['pka0']:.2f}; the true pKa0 is unknown (prior sd "
        f"{model['prior']['std']['pka0']}). pKa' = pKa0 + dpKa/dT (T-25) - 3 A_DH(T) (sqrt(I)/(1+sqrt(I)) - 0.3 I) (Davies). "
        f"Buffer: {c['buffer_total_mM']:.0f} mM acetate below pH {0.5 * (4.76 + 7.20):.2f}, phosphate above; I includes NaCl and buffer ions. "
        f"A = l c (f_a eps_a + f_b eps_b), f_b = 1/(1+10^(pKa'-pH)), l = V/{area:.2f} mm^2. Gaussian bands: acid "
        f"{acid[0]:.0f} nm (eps {acid[1]:.3g}, sd {acid[2]:.0f} nm), base {base[0]:.0f} nm (eps {base[1]:.3g}, sd {base[2]:.0f} nm); "
        "unknown scale factors exp(log_eps_acid), exp(log_eps_base) (prior sd 0.15) and a common band shift (prior sd 6 nm). "
        "Sensitivity = l c |eps_b - eps_a| ln10 f_a f_b."
    )
    return objective, notes


# ------------------------------------------------------------------ electrolyte


def _electrolyte_scenario(rng: np.random.Generator, ood: bool) -> tuple[dict, dict]:
    salt = "KCl" if ood else "NaCl"
    sp = pc.SALT_CONDUCTIVITY_PARAMS[salt]
    stock_m = float(rng.choice([3.0, 3.5]) if salt == "KCl" else rng.choice([3.0, 4.0, 5.0]))
    active = _choose_active(rng, ELECTROLYTE_POOL, ood, "ethanol_frac", ("ethanol_frac", "temp_c"))
    t_lo, t_hi = (30.0, 60.0) if ood else (15.0, 45.0)
    pool_defs = {
        "salt_M": {"name": "salt_M", "unit": "M", "lo": 0.1, "hi": min(3.0, _grid(0.9 * stock_m, 0.05)), "resolution": 0.05},
        "glycerol_frac": {"name": "glycerol_frac", "unit": "v/v", "lo": 0.0, "hi": 0.5, "resolution": 0.01},
        "temp_c": {"name": "temp_c", "unit": "C", "lo": t_lo, "hi": t_hi, "resolution": 1.0},
        "buffer_mM": {"name": "buffer_mM", "unit": "mM", "lo": 0.0, "hi": 100.0, "resolution": 1.0},
        "fill_vol_ul": {"name": "fill_vol_ul", "unit": "uL", "lo": 60.0, "hi": 340.0, "resolution": 5.0},
        "ethanol_frac": {"name": "ethanol_frac", "unit": "v/v", "lo": 0.0, "hi": 0.1, "resolution": 0.005},
    }
    defaults = {"salt_M": 1.0, "glycerol_frac": 0.0, "temp_c": 0.5 * (t_lo + t_hi), "buffer_mM": 20.0, "fill_vol_ul": 200.0, "ethanol_frac": 0.0}
    param_names = ["log_kmax_scale", "mu", "a", "B_K", "G12"]
    vtf = pc.VTF_PARAMS
    visc = pc.VISCOSITY_PARAMS
    theta = {
        "log_kmax_scale": _u(rng, -0.1, 0.1),
        "mu": sp["mu"] * _u(rng, 0.85, 1.15),
        "a": sp["a"] + _u(rng, -0.08, 0.08),
        "B_K": vtf["B_K"] * _u(rng, 0.9, 1.1),
        "G12": _u(rng, 3.5, 4.5),
    }
    prior_mean = {"log_kmax_scale": 0.0, "mu": sp["mu"], "a": sp["a"], "B_K": vtf["B_K"], "G12": visc["G12"]}
    prior_std = {"log_kmax_scale": 0.1, "mu": 0.15 * sp["mu"], "a": 0.06, "B_K": 40.0, "G12": 0.4}
    stocks = {
        "salt": _stock({salt: stock_m}, "M", conc_mM=stock_m * 1000.0),
        "glycerol": _stock({"glycerol": 1.0}, "v/v", vol_frac=1.0),
        "buffer": _stock({"NaH2PO4": 250.0, "Na2HPO4": 250.0}, "mM", conc_mM=500.0),
        "ethanol": _stock({"ethanol": 0.2}, "v/v", vol_frac=0.2),
    }
    consts = {
        "salt": salt,
        "ca_k_max": sp["k_max"],
        "ca_b": sp["b"],
        "vtf_T0_K": vtf["T0_K"],
        "vtf_t_ref_K": vtf["t_ref_K"],
        "eta_water": visc["eta_water"],
        "eta_glycerol": visc["eta_glycerol"],
        "eta_ethanol": 1.074,
        "G_we": 8.0,
        "walden": 0.8,
        "ethanol_dielectric_drop": 1.5,
        "ethanol_volatility": 2.5,
        "buffer_molar_cond": 60.0,
        "psat_25_mmhg": pc.antoine_psat_mmhg(25.0),
        "hold_s": round(_u(rng, 3.0, 8.0) * 3600.0, 0),
        "kappa_ref": 100.0,
        "eta_cap": round(_u(rng, 1.6, 3.0), 3),
        "w_eta": round(_u(rng, 0.1, 0.3), 3),
        "w_evap": round(_u(rng, 3.0, 8.0), 3),
        "w_cost": 1.0,
        "cost_salt_per_M": round(_u(rng, 0.25, 0.6), 3),
        "cost_glycerol_per_frac": round(_u(rng, 0.5, 2.0), 3),
        "cost_buffer_per_mM": round(_u(rng, 0.002, 0.006), 5),
        "cost_ethanol_per_frac": 1.0,
        "w_buf": round(_u(rng, 0.1, 0.3), 3),
        "buf_b0_mM": round(_u(rng, 10.0, 30.0), 2),
        "w_wet": round(_u(rng, 0.05, 0.15), 3) if ood else 0.0,
    }
    model = {
        "kind": "electrolyte",
        "factors": [pool_defs[n] for n in active],
        "fixed": {n: defaults[n] for n in ELECTROLYTE_POOL if n not in active},
        "consts": consts,
        "stocks": stocks,
        "pipettes": list(DEFAULT_PIPETTES),
        "plate": PLATE,
        "param_names": param_names,
        "prior": {"mean": prior_mean, "std": prior_std},
    }
    return model, theta


def _electrolyte_notes(model: dict) -> tuple[str, str]:
    c = model["consts"]
    pm, ps = model["prior"]["mean"], model["prior"]["std"]
    objective = (
        f"Maximize the utility U = ln(kappa/{c['kappa_ref']:.0f}) - {c['w_eta']} eta/{c['eta_cap']} - 4 max(0, eta/{c['eta_cap']} - 1)^2 "
        f"- {c['w_evap']} evap_frac - cost + {c['w_buf']} (1 - exp(-buffer_mM/{c['buf_b0_mM']}))"
        + (f" + {c['w_wet']} (1 - exp(-ethanol_frac/0.03))" if c["w_wet"] else "")
        + " for a water/glycerol " + c["salt"] + " electrolyte."
    )
    notes = (
        f"Conductivity: Casteel-Amis kappa = k_max exp(log_kmax_scale) (c/mu)^a exp({c['ca_b']} (c-mu)^2 - (a/mu)(c-mu)) with "
        f"k_max {c['ca_k_max']} mS/cm, plus {c['buffer_molar_cond']} mS/cm per M phosphate; times the VTF factor "
        f"exp(-B/(T-{c['vtf_T0_K']}) + B/({c['vtf_t_ref_K']}-{c['vtf_T0_K']})), times (eta_w/eta_25)^{c['walden']} (Walden) "
        f"and (1 - {c['ethanol_dielectric_drop']} ethanol_frac). Viscosity: Grunberg-Nissan ln eta_25 = x_w ln {c['eta_water']} + "
        f"x_g ln {c['eta_glycerol']} + x_e ln {c['eta_ethanol']} + G12 x_w x_g + {c['G_we']} x_w x_e (mole fractions), eta = eta_25 / VTF. "
        f"Evaporation: Antoine P_sat(T)/P_sat(25 C) x (x_w + {c['ethanol_volatility']} x_e) x 1e-5 uL/mm^2/s x well area x "
        f"{c['hold_s']:.0f} s, as a fraction of the fill volume. Cost per 200 uL: {c['cost_salt_per_M']}/M salt, "
        f"{c['cost_glycerol_per_frac']}/v/v glycerol, {c['cost_buffer_per_mM']}/mM buffer, {c['cost_ethanol_per_frac']}/v/v ethanol, "
        f"scaled by fill volume. Unknown constants (prior mean, sd): log_kmax_scale (0, {ps['log_kmax_scale']}), "
        f"mu ({pm['mu']}, {ps['mu']:.3g}) M, a ({pm['a']}, {ps['a']}), B ({pm['B_K']}, {ps['B_K']}) K, G12 ({pm['G12']}, {ps['G12']})."
    )
    return objective, notes


# --------------------------------------------------------------------- assembly


def _round_sig(v: float, digits: int = 6) -> float:
    if v == 0 or not math.isfinite(v):
        return 0.0
    return float(round(v, digits - 1 - int(math.floor(math.log10(abs(v))))))


def _observations(land: Landscape, rng: np.random.Generator) -> list[dict[str, Any]]:
    n_obs = int(rng.integers(6, 21))
    n_rep = int(rng.integers(0, n_obs // 4 + 1))
    uniq = land.sample_feasible(rng, n_obs - n_rep)
    rows = [uniq[i] for i in range(uniq.shape[0])]
    rows += [uniq[int(rng.integers(0, uniq.shape[0]))] for _ in range(n_rep)]
    counts: dict[tuple, int] = {}
    obs = []
    for r in rows:
        key = tuple(np.round(r, 9))
        rep = counts.get(key, 0)
        counts[key] = rep + 1
        obs.append({"x": land.vec_to_x(r), "y": _round_sig(land.observe_noisy(r, rng)), "replicate": rep})
    return obs


def _try_build(seed: int, split: str, attempt: int) -> dict[str, Any] | None:
    ood = split == "test_ood"
    rng = np.random.default_rng([SKILL3_CODE, SPLITS.index(split), seed, attempt])
    kind = "indicator_assay" if rng.uniform() < 0.5 else "electrolyte"
    if kind == "indicator_assay":
        model, theta = _indicator_scenario(rng, ood)
        objective, notes = _indicator_notes(model)
    else:
        model, theta = _electrolyte_scenario(rng, ood)
        objective, notes = _electrolyte_notes(model)
    assert_benign_text(objective + " " + notes)

    land = make_landscape(model, theta)
    try:
        x_star, f_star = land.true_optimum()
        f_rand = land.random_baseline_median(np.random.default_rng([seed, attempt, 256]), 256)
    except RuntimeError:
        return None
    span = f_star - f_rand
    if not math.isfinite(span) or span <= 1e-6:
        return None
    noise = {"sigma0": _u(rng, 0.02, 0.06) * span, "hetero": _u(rng, 0.0, 1.0), "f_ref": f_rand, "span": span}
    land = make_landscape(model, theta, noise)
    land._opt_cache = (x_star, f_star)

    obs = _observations(land, rng)
    ys = np.array([o["y"] for o in obs])
    k_inc = int(np.argmax(ys))
    inc_true = land.evaluate_true(obs[k_inc]["x"])
    if normalized_regret(inc_true, f_star, span) < MIN_INCUMBENT_REGRET:
        return None

    batch_size = int(rng.integers(4, 13))
    item: dict[str, Any] = {
        "id": f"s3-{split}-{seed}",
        "skill": "design",
        "split": split,
        "seed": int(seed),
        "input": {
            "landscape": kind,
            "factors": model["factors"],
            "fixed": model["fixed"],
            "objective": objective,
            "physics_notes": notes,
            "param_names": model["param_names"],
            "budget": {"batch_size": batch_size, "rounds_left": int(rng.integers(1, 5))},
            "stocks": model["stocks"],
            "pipettes": model["pipettes"],
            "plate": model["plate"],
            "observations": obs,
            "model": model,
        },
    }
    grid = naive_grid_baseline(item)
    grid_best = float(np.max(land.response(land.as_matrix(grid["next_batch"]))))
    grid_r = float(np.clip(1.0 - normalized_regret(grid_best, f_star, span), 0.0, 1.0))
    if grid_r > MAX_GRID_R_REGRET:
        return None

    near = land.near_optimal_set(f_star, span, np.random.default_rng([seed, attempt, 17]))
    X_obs = land.as_matrix([o["x"] for o in obs])
    xs = land.x_to_vec(x_star).reshape(1, -1)
    info_ref = info_gain(land, X_obs, np.repeat(xs, batch_size, axis=0), land.as_matrix(near))
    item["hidden"] = {
        "theta": {k: float(v) for k, v in theta.items()},
        "noise": {k: float(v) for k, v in noise.items()},
        "x_star": x_star,
        "f_star": float(f_star),
        "f_rand": float(f_rand),
        "span": float(span),
        "near_opt": near,
        "incumbent": {"x": obs[k_inc]["x"], "y_obs": obs[k_inc]["y"], "f_true": float(inc_true)},
        "info_ref": float(info_ref),
        "grid_r_regret": grid_r,
        "attempt": attempt,
    }
    item["hidden"].update(random_batch_reference(land, item))
    item["oracle_output"] = {
        "analysis": {
            "est_params": {k: _round_sig(float(v)) for k, v in theta.items()},
            "predicted_optimum": dict(x_star),
            "predicted_value": _round_sig(float(f_star)),
        },
        "next_batch": [dict(x_star) for _ in range(batch_size)],
        "rationale": "True-parameter optimum replicated across the batch.",
    }
    item["teacher_output"] = solve_teacher(public_item(item))
    return item


def generate_skill3_item(seed: int, split: str) -> dict[str, Any]:
    """Deterministically generate one Skill 3 item for ``split`` (see module docstring)."""
    split = canonical_split(split)
    for attempt in range(MAX_ATTEMPTS):
        item = _try_build(int(seed), split, attempt)
        if item is not None:
            return item
    raise RuntimeError(f"no scenario passed the ceiling filter for seed={seed}, split={split}")
