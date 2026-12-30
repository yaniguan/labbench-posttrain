"""Tests for the closed-form physical chemistry in ``labpt.showcase.physchem``."""

from __future__ import annotations

import math

import numpy as np
import pytest

from labpt.showcase import physchem as pc

# ----------------------------------------------------------------- Beer-Lambert


def test_beer_lambert_matches_closed_form_at_band_maximum():
    a = pc.beer_lambert_abs({"tartrazine": 0.02}, 1.0, 427.0)
    assert a == pytest.approx(2.7e4 * 0.02e-3 * 1.0)


def test_beer_lambert_is_linear_in_concentration_and_path():
    base = pc.beer_lambert_abs({"brilliant_blue_fcf": 0.005}, 0.5, 630.0)
    assert pc.beer_lambert_abs({"brilliant_blue_fcf": 0.010}, 0.5, 630.0) == pytest.approx(2 * base)
    assert pc.beer_lambert_abs({"brilliant_blue_fcf": 0.005}, 1.5, 630.0) == pytest.approx(3 * base)
    assert pc.beer_lambert_abs({"brilliant_blue_fcf": 0.005}, 0.0, 630.0) == 0.0
    concs = np.linspace(0.0, 0.02, 9)
    values = [pc.beer_lambert_abs({"tartrazine": float(c)}, 0.6, 450.0) for c in concs]
    slope, intercept = np.polyfit(concs, values, 1)
    assert intercept == pytest.approx(0.0, abs=1e-12)
    assert np.allclose(np.polyval([slope, intercept], concs), values, rtol=0, atol=1e-12)


def test_beer_lambert_is_additive_and_ignores_transparent_species():
    a1 = pc.beer_lambert_abs({"tartrazine": 0.01}, 1.0, 500.0)
    a2 = pc.beer_lambert_abs({"brilliant_blue_fcf": 0.002}, 1.0, 500.0)
    mix = pc.beer_lambert_abs({"tartrazine": 0.01, "brilliant_blue_fcf": 0.002, "NaCl": 150.0, "sucrose": 10.0}, 1.0, 500.0)
    assert mix == pytest.approx(a1 + a2)
    assert pc.beer_lambert_abs({"NaCl": 1000.0, "glycerol": 100.0}, 1.0, 450.0) == 0.0


def test_beer_lambert_wavelength_peaks_at_band_maximum():
    values = {lam: pc.beer_lambert_abs({"tartrazine": 0.01}, 1.0, lam) for lam in (380.0, 427.0, 480.0)}
    assert values[427.0] > values[380.0]
    assert values[427.0] > values[480.0]


def test_beer_lambert_indicator_follows_ph():
    acid = pc.beer_lambert_abs({"bromothymol_blue": 0.02}, 1.0, 616.0, ph=4.0)
    mid = pc.beer_lambert_abs({"bromothymol_blue": 0.02}, 1.0, 616.0, ph=7.1)
    base = pc.beer_lambert_abs({"bromothymol_blue": 0.02}, 1.0, 616.0, ph=11.0)
    assert acid < mid < base
    eps_base = pc.band_absorptivity(pc.INDICATOR_PARAMS["bromothymol_blue"]["base_bands"], 616.0)
    assert base == pytest.approx(eps_base * 0.02e-3, rel=1e-3)
    assert pc.beer_lambert_abs({"bromothymol_blue": 0.04}, 1.0, 616.0, ph=7.1) == pytest.approx(2 * mid)


def test_beer_lambert_species_params_override():
    params = {"tartrazine": {"bands": ((500.0, 1000.0, 10.0),)}}
    assert pc.beer_lambert_abs({"tartrazine": 1.0}, 1.0, 500.0, species_params=params) == pytest.approx(1.0)


def test_beer_lambert_errors():
    with pytest.raises(ValueError, match="pH"):
        pc.beer_lambert_abs({"phenol_red": 0.01}, 1.0, 558.0)
    with pytest.raises(ValueError):
        pc.beer_lambert_abs({"methylene_blue": 0.01}, 1.0, 660.0)
    with pytest.raises(ValueError):
        pc.beer_lambert_abs({"tartrazine": -0.01}, 1.0, 427.0)
    with pytest.raises(ValueError):
        pc.beer_lambert_abs({"tartrazine": 0.01}, -1.0, 427.0)


# ----------------------------------------------------------------- Davies / HH


def test_debye_huckel_a_at_25c():
    assert pc.debye_huckel_a(25.0) == pytest.approx(0.509, abs=0.003)
    assert pc.debye_huckel_a(60.0) > pc.debye_huckel_a(25.0)


def test_davies_activity_values_and_scaling():
    assert pc.davies_activity_log10(1, 0.0) == 0.0
    assert pc.davies_activity_log10(0, 0.5) == 0.0
    a = pc.debye_huckel_a(25.0)
    expected = -a * (math.sqrt(0.1) / (1 + math.sqrt(0.1)) - 0.03)
    assert pc.davies_activity_log10(1, 0.1) == pytest.approx(expected)
    assert 10 ** pc.davies_activity_log10(1, 0.1) == pytest.approx(0.78, abs=0.01)
    assert pc.davies_activity_log10(-1, 0.1) == pc.davies_activity_log10(1, 0.1)
    assert pc.davies_activity_log10(2, 0.1) == pytest.approx(4 * pc.davies_activity_log10(1, 0.1))
    assert pc.davies_activity_log10(3, 0.1) == pytest.approx(9 * pc.davies_activity_log10(1, 0.1))
    gammas = [pc.davies_activity_log10(1, i) for i in (0.001, 0.01, 0.05, 0.1)]
    assert all(x > y for x, y in zip(gammas, gammas[1:]))
    with pytest.raises(ValueError):
        pc.davies_activity_log10(1, -0.1)
    with pytest.raises(ValueError):
        pc.davies_activity_log10(1.5, 0.1)  # type: ignore[arg-type]


def test_hh_equimolar_buffer_at_zero_ionic_strength_equals_pka():
    assert pc.henderson_hasselbalch_ph(50.0, 50.0, 4.76) == pytest.approx(4.76)
    assert pc.henderson_hasselbalch_ph(10.0, 100.0, 4.76) == pytest.approx(5.76)
    assert pc.henderson_hasselbalch_ph(100.0, 10.0, 7.20, z_acid=-1, z_base=-2) == pytest.approx(6.20)


def test_hh_ionic_strength_shift_matches_davies():
    i = 0.15
    ph = pc.henderson_hasselbalch_ph(50.0, 50.0, 7.20, ionic_strength_M=i, z_acid=-1, z_base=-2)
    expected_shift = pc.davies_activity_log10(-2, i) - pc.davies_activity_log10(-1, i)
    assert ph == pytest.approx(7.20 + expected_shift)
    assert expected_shift < -0.2  # phosphate pKa2 drops by about 0.3 at physiological ionic strength
    ph_acetate = pc.henderson_hasselbalch_ph(50.0, 50.0, 4.76, ionic_strength_M=i)
    assert ph_acetate < 4.76


def test_hh_ratio_round_trip():
    for target, pka, i, za, zb in [(7.0, 7.20, 0.1, -1, -2), (5.0, 4.76, 0.05, 0, -1), (4.2, 4.76, 0.0, -1, -2)]:
        ratio = pc.hh_ratio_for_target_ph(target, pka, i, za, zb)
        assert ratio > 0
        ph = pc.henderson_hasselbalch_ph(20.0, 20.0 * ratio, pka, i, za, zb)
        assert ph == pytest.approx(target, abs=1e-12)


def test_hh_errors():
    with pytest.raises(ValueError):
        pc.henderson_hasselbalch_ph(0.0, 10.0, 4.76)
    with pytest.raises(ValueError):
        pc.henderson_hasselbalch_ph(10.0, 10.0, 4.76, z_acid=0, z_base=-2)


def test_indicator_fractions():
    fa, fb = pc.indicator_acid_base_fractions(7.10, 7.10)
    assert fa == pytest.approx(0.5) and fb == pytest.approx(0.5)
    for ph in (3.0, 6.5, 7.1, 9.0):
        fa, fb = pc.indicator_acid_base_fractions(ph, 7.10, 0.1)
        assert fa + fb == pytest.approx(1.0)
        assert 0.0 <= fb <= 1.0
    assert pc.indicator_acid_base_fractions(10.0, 7.10)[1] > 0.99
    assert pc.indicator_acid_base_fractions(4.0, 7.10)[0] > 0.99
    # Higher ionic strength lowers pKa' of the HIn-/In2- pair, so more base form at fixed pH.
    assert pc.indicator_acid_base_fractions(7.1, 7.1, 0.2)[1] > pc.indicator_acid_base_fractions(7.1, 7.1, 0.0)[1]


def test_solution_ph_and_ionic_strength():
    assert pc.ionic_strength_M({"NaCl": 100.0}) == pytest.approx(0.1)
    assert pc.ionic_strength_M({"Na2HPO4": 10.0}) == pytest.approx(0.03)
    assert pc.ionic_strength_M({"sucrose": 500.0, "glycerol": 100.0}) == 0.0
    concs = {"NaH2PO4": 20.0, "Na2HPO4": 20.0}
    ph = pc.solution_ph(concs)
    i = pc.ionic_strength_M(concs)
    assert ph == pytest.approx(pc.henderson_hasselbalch_ph(20.0, 20.0, 7.20, i, -1, -2))
    assert pc.solution_ph({"NaCl": 150.0}) == pc.UNBUFFERED_PH
    assert pc.solution_ph({"CH3COOH": 100.0}) == pytest.approx(0.5 * (4.76 + 1.0))
    assert pc.solution_ph({"CH3COONa": 100.0}) > 7.0


# ----------------------------------------------------------------- Casteel-Amis / VTF


def test_casteel_amis_peak_at_mu():
    p = pc.SALT_CONDUCTIVITY_PARAMS["NaCl"]
    assert pc.casteel_amis_conductivity(p["mu"], **p) == pytest.approx(p["k_max"])
    grid = np.linspace(0.05, 2 * p["mu"], 400)
    values = [pc.casteel_amis_conductivity(float(c), **p) for c in grid]
    assert grid[int(np.argmax(values))] == pytest.approx(p["mu"], abs=grid[1] - grid[0])
    assert max(values) <= p["k_max"] * (1 + 1e-12)
    assert pc.casteel_amis_conductivity(0.0, **p) == 0.0


def test_casteel_amis_reproduces_tabulated_conductivity():
    # Tabulated values at 25 C (mS/cm): NaCl 10.7 / 85.8, KCl 12.9 / 111.9 at 0.1 / 1.0 M.
    for salt, (k01, k1) in {"NaCl": (10.7, 85.8), "KCl": (12.9, 111.9)}.items():
        p = pc.SALT_CONDUCTIVITY_PARAMS[salt]
        assert pc.casteel_amis_conductivity(0.1, **p) == pytest.approx(k01, rel=0.12)
        assert pc.casteel_amis_conductivity(1.0, **p) == pytest.approx(k1, rel=0.05)


def test_casteel_amis_errors():
    with pytest.raises(ValueError):
        pc.casteel_amis_conductivity(-0.1, 100.0, 1.0, 1.0, 0.0)
    with pytest.raises(ValueError):
        pc.casteel_amis_conductivity(0.1, 100.0, 0.0, 1.0, 0.0)


def test_vtf_temperature_monotonic_and_reference():
    p = pc.VTF_PARAMS
    assert pc.vtf_temp_factor(p["t_ref_K"], p["t_ref_K"], p["B_K"], p["T0_K"]) == pytest.approx(1.0)
    temps = np.linspace(278.15, 343.15, 14)
    factors = [pc.vtf_temp_factor(float(t), p["t_ref_K"], p["B_K"], p["T0_K"]) for t in temps]
    assert all(b > a for a, b in zip(factors, factors[1:]))
    one_k = pc.vtf_temp_factor(p["t_ref_K"] + 1.0, p["t_ref_K"], p["B_K"], p["T0_K"])
    assert one_k == pytest.approx(1.02, abs=0.005)
    with pytest.raises(ValueError):
        pc.vtf_temp_factor(150.0, 298.15, 380.0, 160.0)


# ----------------------------------------------------------------- Grunberg-Nissan


def test_grunberg_nissan_endpoints_bounds_and_ideal_limit():
    p = pc.VISCOSITY_PARAMS
    ew, eg, g = p["eta_water"], p["eta_glycerol"], p["G12"]
    assert pc.grunberg_nissan_viscosity(0.0, ew, eg, g) == pytest.approx(ew)
    assert pc.grunberg_nissan_viscosity(1.0, ew, eg, g) == pytest.approx(eg)
    xs = np.linspace(0.0, 1.0, 51)
    values = [pc.grunberg_nissan_viscosity(float(x), ew, eg, g) for x in xs]
    assert all(ew - 1e-12 <= v <= eg + 1e-9 for v in values)
    assert all(b > a for a, b in zip(values, values[1:]))
    ideal = pc.grunberg_nissan_viscosity(0.5, ew, eg, 0.0)
    assert ideal == pytest.approx(math.sqrt(ew * eg))
    assert pc.grunberg_nissan_viscosity(0.5, ew, eg, g) > ideal
    with pytest.raises(ValueError):
        pc.grunberg_nissan_viscosity(1.2, ew, eg, g)


def test_glycerol_solution_viscosity_is_realistic():
    # 50% w/w glycerol at 25 C is about 5-6 mPa*s.
    x = (50 / 92.09) / (50 / 92.09 + 50 / 18.015)
    p = pc.VISCOSITY_PARAMS
    eta = pc.grunberg_nissan_viscosity(x, p["eta_water"], p["eta_glycerol"], p["G12"])
    assert 4.0 < eta < 7.0
    assert pc.solution_viscosity_mPa_s({}) == pytest.approx(p["eta_water"])
    assert pc.solution_viscosity_mPa_s({"glycerol": 2000.0}) > pc.solution_viscosity_mPa_s({"glycerol": 500.0})


# ----------------------------------------------------------------- Antoine evaporation


def test_antoine_vapor_pressure_reference_points():
    assert pc.antoine_psat_mmhg(100.0) == pytest.approx(760.0, abs=1.0)
    assert pc.antoine_psat_mmhg(25.0) == pytest.approx(23.7, abs=0.15)
    with pytest.raises(ValueError):
        pc.antoine_psat_mmhg(150.0)


def test_antoine_evaporation_scaling():
    base = pc.antoine_evaporation_ul(36.96, 25.0, 3600.0)
    assert base == pytest.approx(pc.EVAP_FLUX_UL_PER_MM2_S_25C * 36.96 * 3600.0)
    assert pc.antoine_evaporation_ul(2 * 36.96, 25.0, 3600.0) == pytest.approx(2 * base)
    assert pc.antoine_evaporation_ul(36.96, 25.0, 7200.0) == pytest.approx(2 * base)
    assert pc.antoine_evaporation_ul(36.96, 25.0, 3600.0, edge_factor=3.0) == pytest.approx(3 * base)
    ratio = pc.antoine_evaporation_ul(36.96, 37.0, 3600.0) / base
    assert ratio == pytest.approx(pc.antoine_psat_mmhg(37.0) / pc.antoine_psat_mmhg(25.0))
    assert 1.9 < ratio < 2.1
    assert pc.antoine_evaporation_ul(36.96, 25.0, 0.0) == 0.0
    with pytest.raises(ValueError):
        pc.antoine_evaporation_ul(36.96, 25.0, -1.0)


# ----------------------------------------------------------------- Hagen-Poiseuille


def test_hagen_poiseuille_r4_scaling_and_linearity():
    p = pc.hagen_poiseuille_pressure_kpa(100.0, 0.89, 0.3, 12.0)
    expected = 8 * 0.89e-3 * 12e-3 * 100e-9 / (math.pi * (0.3e-3) ** 4) / 1e3
    assert p == pytest.approx(expected)
    assert pc.hagen_poiseuille_pressure_kpa(100.0, 0.89, 0.15, 12.0) == pytest.approx(16 * p)
    for r in (0.1, 0.2, 0.4, 0.8):
        ratio = pc.hagen_poiseuille_pressure_kpa(50.0, 1.0, r) / pc.hagen_poiseuille_pressure_kpa(50.0, 1.0, 2 * r)
        assert ratio == pytest.approx(16.0)
    assert pc.hagen_poiseuille_pressure_kpa(200.0, 0.89, 0.3, 12.0) == pytest.approx(2 * p)
    assert pc.hagen_poiseuille_pressure_kpa(100.0, 1.78, 0.3, 12.0) == pytest.approx(2 * p)
    assert pc.hagen_poiseuille_pressure_kpa(100.0, 0.89, 0.3, 24.0) == pytest.approx(2 * p)
    with pytest.raises(ValueError):
        pc.hagen_poiseuille_pressure_kpa(100.0, 0.89, 0.0)


# ----------------------------------------------------------------- default tables


def test_default_constant_tables_use_only_allowlisted_species():
    from labpt.showcase.common.safety import ALLOWED_SPECIES

    tables = [
        pc.SPECIES_MOLAR_MASS_G_MOL,
        pc.IONIC_STRENGTH_FACTOR,
        pc.DYE_PARAMS,
        pc.INDICATOR_PARAMS,
        pc.SALT_CONDUCTIVITY_PARAMS,
    ]
    for table in tables:
        assert set(table) <= ALLOWED_SPECIES
    for bp in pc.BUFFER_PARAMS.values():
        assert bp["acid"] in ALLOWED_SPECIES and bp["base"] in ALLOWED_SPECIES
    assert set(pc.SPECIES_MOLAR_MASS_G_MOL) == ALLOWED_SPECIES
