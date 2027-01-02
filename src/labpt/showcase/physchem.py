"""Closed-form physical chemistry for the showcase verifiers.

All models are textbook equations with documented default constants for the
allowlisted species. Nothing here is fitted to the policy's outputs; the
verifiers apply these functions to the simulated state produced by the
policy's actions.

Units: concentrations in mM unless a name says otherwise, ionic strength in
mol/L, molar absorptivity in M^-1 cm^-1, conductivity in mS/cm, viscosity in
mPa*s, pressure in kPa.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from .common.safety import (
    ETHANOL_NEAT_M,
    GLYCEROL_NEAT_M,
    MOLAR_UNIT_FACTORS_TO_MM,
    SOLVENT,
    VOL_FRAC_UNIT_FACTORS,
    normalize_unit,
    validate_composition,
    validate_species,
)

WATER_MOLARITY_M = 55.35
NEAT_MOLARITY_M: dict[str, float] = {"ethanol": ETHANOL_NEAT_M, "glycerol": GLYCEROL_NEAT_M, "water": WATER_MOLARITY_M}

SPECIES_MOLAR_MASS_G_MOL: dict[str, float] = {
    "water": 18.015,
    "NaCl": 58.44,
    "KCl": 74.55,
    "sucrose": 342.30,
    "glycerol": 92.09,
    "ethanol": 46.07,
    "NaH2PO4": 119.98,
    "Na2HPO4": 141.96,
    "CH3COOH": 60.05,
    "CH3COONa": 82.03,
    "citric_acid": 192.12,
    "Na3_citrate": 258.07,
    "tartrazine": 534.36,
    "brilliant_blue_fcf": 792.85,
    "bromocresol_green": 698.01,
    "bromothymol_blue": 624.38,
    "phenol_red": 354.38,
}

# Ionic strength contributed per mol/L of each species, 0.5 * sum(nu_i * z_i^2),
# assuming full dissociation of salts and an undissociated neutral acid form.
IONIC_STRENGTH_FACTOR: dict[str, float] = {
    "NaCl": 1.0,
    "KCl": 1.0,
    "NaH2PO4": 1.0,
    "Na2HPO4": 3.0,
    "CH3COOH": 0.0,
    "CH3COONa": 1.0,
    "citric_acid": 0.0,
    "Na3_citrate": 6.0,
    "tartrazine": 6.0,
    "brilliant_blue_fcf": 3.0,
    "bromocresol_green": 1.0,
    "bromothymol_blue": 1.0,
    "phenol_red": 1.0,
}

# Buffer pairs: thermodynamic pKa at 25 C and the charges of the acid/base forms.
# Citrate is triprotic; the H2Cit-/HCit2- pair around pKa2 is used as an HH approximation.
BUFFER_PARAMS: dict[str, dict[str, Any]] = {
    "phosphate": {"acid": "NaH2PO4", "base": "Na2HPO4", "pka0": 7.20, "z_acid": -1, "z_base": -2},
    "acetate": {"acid": "CH3COOH", "base": "CH3COONa", "pka0": 4.76, "z_acid": 0, "z_base": -1},
    "citrate": {
        "acid": "citric_acid",
        "base": "Na3_citrate",
        "pka0": 4.76,
        "pkas": (3.13, 4.76, 6.40),
        "z_acid": -1,
        "z_base": -2,
    },
}

# Absorption bands are Gaussians (lambda_max_nm, epsilon_max_M^-1cm^-1, sigma_nm).
DYE_PARAMS: dict[str, dict[str, Any]] = {
    "tartrazine": {"bands": ((427.0, 2.7e4, 40.0),)},
    "brilliant_blue_fcf": {"bands": ((630.0, 1.3e5, 30.0),)},
}

# Sulfonephthalein indicators: HIn- (acid form) <-> In2- (base form).
INDICATOR_PARAMS: dict[str, dict[str, Any]] = {
    "bromocresol_green": {
        "pka0": 4.70,
        "z_acid": -1,
        "z_base": -2,
        "acid_bands": ((444.0, 1.9e4, 45.0),),
        "base_bands": ((617.0, 4.0e4, 40.0),),
    },
    "bromothymol_blue": {
        "pka0": 7.10,
        "z_acid": -1,
        "z_base": -2,
        "acid_bands": ((433.0, 1.6e4, 45.0),),
        "base_bands": ((616.0, 3.8e4, 40.0),),
    },
    "phenol_red": {
        "pka0": 7.90,
        "z_acid": -1,
        "z_base": -2,
        "acid_bands": ((430.0, 2.3e4, 40.0),),
        "base_bands": ((558.0, 5.6e4, 35.0),),
    },
}

# Casteel-Amis parameters for aqueous salts at 25 C (k_max in mS/cm, mu in mol/L),
# chosen to reproduce tabulated conductivity at 0.1 M and 1 M within about 10%.
SALT_CONDUCTIVITY_PARAMS: dict[str, dict[str, float]] = {
    "NaCl": {"k_max": 251.0, "mu": 5.0, "a": 0.95, "b": -0.02},
    "KCl": {"k_max": 268.0, "mu": 4.0, "a": 0.95, "b": -0.03},
}

# VTF temperature dependence of aqueous electrolyte conductivity (about +2%/K at 25 C).
VTF_PARAMS: dict[str, float] = {"B_K": 380.0, "T0_K": 160.0, "t_ref_K": 298.15}

# Water/glycerol viscosity at 25 C and the Grunberg-Nissan interaction parameter.
VISCOSITY_PARAMS: dict[str, float] = {"eta_water": 0.890, "eta_glycerol": 934.0, "G12": 4.0}

# Antoine constants for water (P in mmHg, T in C, valid 1-100 C).
ANTOINE_WATER: dict[str, float] = {"A": 8.07131, "B": 1730.63, "C": 233.426}
# Evaporative flux from an open well at 25 C into dry air, uL per mm^2 per second.
EVAP_FLUX_UL_PER_MM2_S_25C = 1.0e-5

KELVIN = 273.15


def _require_finite(name: str, value: float, *, min_value: float | None = None, strict: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    v = float(value)
    if min_value is not None and (v < min_value or (strict and v == min_value)):
        op = ">" if strict else ">="
        raise ValueError(f"{name} must be {op} {min_value}, got {value!r}")
    return v


def water_density_g_ml(temp_c: float) -> float:
    """Density of water (g/mL), Thiesen-type correlation valid 0-100 C."""
    t = temp_c
    return 1.0 - ((t - 3.9863) ** 2 * (t + 288.9414)) / (508929.2 * (t + 68.12963))


def water_dielectric(temp_c: float) -> float:
    """Relative permittivity of water (Malmberg-Maryott), valid 0-100 C."""
    t = temp_c
    return 87.740 - 0.40008 * t + 9.398e-4 * t**2 - 1.410e-6 * t**3


def debye_huckel_a(temp_c: float = 25.0) -> float:
    """Debye-Huckel ``A`` constant (log10 basis, (L/mol)^0.5); about 0.51 at 25 C."""
    t = _require_finite("temp_c", temp_c)
    if not 0.0 <= t <= 100.0:
        raise ValueError(f"temp_c must be within [0, 100] C, got {temp_c!r}")
    eps_t = water_dielectric(t) * (t + KELVIN)
    return 1.82483e6 * math.sqrt(water_density_g_ml(t)) / eps_t**1.5


def davies_activity_log10(z: int, ionic_strength_M: float, temp_c: float = 25.0) -> float:
    """Davies equation: ``log10(gamma) = -A z^2 (sqrt(I)/(1+sqrt(I)) - 0.3 I)``."""
    if isinstance(z, bool) or not isinstance(z, int):
        raise ValueError(f"charge z must be an integer, got {z!r}")
    ionic = _require_finite("ionic_strength_M", ionic_strength_M, min_value=0.0)
    if z == 0 or ionic == 0.0:
        return 0.0
    sq = math.sqrt(ionic)
    return -debye_huckel_a(temp_c) * z * z * (sq / (1.0 + sq) - 0.3 * ionic)


def apparent_pka(
    pka0: float,
    ionic_strength_M: float = 0.0,
    z_acid: int = 0,
    z_base: int = -1,
    temp_c: float = 25.0,
) -> float:
    """Concentration-based pKa': ``pKa0 + log10(gamma_base) - log10(gamma_acid)``."""
    _require_finite("pka0", pka0)
    if z_base != z_acid - 1:
        raise ValueError(f"base charge must be acid charge - 1, got z_acid={z_acid}, z_base={z_base}")
    return (
        pka0
        + davies_activity_log10(z_base, ionic_strength_M, temp_c)
        - davies_activity_log10(z_acid, ionic_strength_M, temp_c)
    )


def henderson_hasselbalch_ph(
    acid_mM: float,
    base_mM: float,
    pka0: float,
    ionic_strength_M: float = 0.0,
    z_acid: int = 0,
    z_base: int = -1,
    temp_c: float = 25.0,
) -> float:
    """Buffer pH from HH with a Davies activity correction of the pKa."""
    a = _require_finite("acid_mM", acid_mM, min_value=0.0, strict=True)
    b = _require_finite("base_mM", base_mM, min_value=0.0, strict=True)
    return apparent_pka(pka0, ionic_strength_M, z_acid, z_base, temp_c) + math.log10(b / a)


def hh_ratio_for_target_ph(
    target_ph: float,
    pka0: float,
    ionic_strength_M: float = 0.0,
    z_acid: int = 0,
    z_base: int = -1,
    temp_c: float = 25.0,
) -> float:
    """Return ``[base]/[acid]`` that gives ``target_ph`` (inverse of :func:`henderson_hasselbalch_ph`)."""
    ph = _require_finite("target_ph", target_ph)
    return 10.0 ** (ph - apparent_pka(pka0, ionic_strength_M, z_acid, z_base, temp_c))


def indicator_acid_base_fractions(
    ph: float,
    pka0: float,
    ionic_strength_M: float = 0.0,
    temp_c: float = 25.0,
    *,
    z_acid: int = -1,
    z_base: int = -2,
) -> tuple[float, float]:
    """Return ``(f_acid, f_base)`` of an indicator; defaults are sulfonephthalein charges."""
    p = _require_finite("ph", ph)
    pka = apparent_pka(pka0, ionic_strength_M, z_acid, z_base, temp_c)
    f_base = 1.0 / (1.0 + 10.0 ** (pka - p))
    return 1.0 - f_base, f_base


def band_absorptivity(bands: tuple[tuple[float, float, float], ...], wavelength_nm: float) -> float:
    """Molar absorptivity (M^-1 cm^-1) of a sum of Gaussian bands at ``wavelength_nm``."""
    total = 0.0
    for lam_max, eps_max, sigma in bands:
        total += eps_max * math.exp(-0.5 * ((wavelength_nm - lam_max) / sigma) ** 2)
    return total


def default_optical_params() -> dict[str, dict[str, Any]]:
    params: dict[str, dict[str, Any]] = {k: dict(v) for k, v in DYE_PARAMS.items()}
    params.update({k: dict(v) for k, v in INDICATOR_PARAMS.items()})
    return params


def beer_lambert_abs(
    concs_mM: Mapping[str, float],
    path_len_cm: float,
    wavelength_nm: float,
    ph: float | None = None,
    ionic_strength_M: float = 0.0,
    species_params: Mapping[str, Mapping[str, Any]] | None = None,
) -> float:
    """Absorbance ``A = l * sum_i eps_i(lambda) * c_i``.

    Dyes use their Gaussian bands directly. Indicators split into acid and
    base forms using Davies-corrected HH fractions, which requires ``ph``.
    Non-absorbing allowlisted species contribute nothing; species outside the
    allowlist raise ``ValueError``. ``species_params`` overrides the default
    entry of each species it names.
    """
    path = _require_finite("path_len_cm", path_len_cm, min_value=0.0)
    lam = _require_finite("wavelength_nm", wavelength_nm, min_value=0.0, strict=True)
    params = default_optical_params()
    if species_params:
        for name, p in species_params.items():
            params[validate_species(name)] = dict(p)
    total = 0.0
    for raw_name, raw_c in concs_mM.items():
        name = validate_species(raw_name)
        c = _require_finite(f"concentration of {raw_name}", raw_c, min_value=0.0)
        p = params.get(name)
        if p is None or c == 0.0:
            continue
        if "bands" in p:
            eps = band_absorptivity(p["bands"], lam)
        else:
            if ph is None:
                raise ValueError(f"indicator {name!r} requires a pH")
            f_acid, f_base = indicator_acid_base_fractions(
                ph, p["pka0"], ionic_strength_M, z_acid=p.get("z_acid", -1), z_base=p.get("z_base", -2)
            )
            eps = f_acid * band_absorptivity(p["acid_bands"], lam) + f_base * band_absorptivity(p["base_bands"], lam)
        total += eps * c * 1e-3
    return total * path


def ionic_strength_M(concs_mM: Mapping[str, float]) -> float:
    """Ionic strength (mol/L) of a solution from :data:`IONIC_STRENGTH_FACTOR`."""
    total = 0.0
    for raw_name, c in concs_mM.items():
        name = validate_species(raw_name)
        total += IONIC_STRENGTH_FACTOR.get(name, 0.0) * float(c) * 1e-3
    return total


UNBUFFERED_PH = 7.0


def solution_ph(concs_mM: Mapping[str, float], temp_c: float = 25.0) -> float:
    """Approximate pH of a solution of allowlisted species.

    The buffer pair with the largest total concentration sets the pH by HH.
    A lone acid or base form uses the weak-acid or weak-base square-root
    approximation. A solution with no buffer species is taken as pH 7.
    """
    concs = {validate_species(k): float(v) for k, v in concs_mM.items()}
    ionic = ionic_strength_M(concs)
    best: tuple[float, dict[str, Any]] | None = None
    for bp in BUFFER_PARAMS.values():
        ca, cb = concs.get(bp["acid"], 0.0), concs.get(bp["base"], 0.0)
        if ca > 0.0 and cb > 0.0 and (best is None or ca + cb > best[0]):
            best = (ca + cb, bp)
    if best is not None:
        bp = best[1]
        return henderson_hasselbalch_ph(
            concs[bp["acid"]], concs[bp["base"]], bp["pka0"], ionic, bp["z_acid"], bp["z_base"], temp_c
        )
    single: tuple[float, str, dict[str, Any]] | None = None
    for bp in BUFFER_PARAMS.values():
        for form in ("acid", "base"):
            c = concs.get(bp[form], 0.0)
            if c > 0.0 and (single is None or c > single[0]):
                single = (c, form, bp)
    if single is None:
        return UNBUFFERED_PH
    c_mM, form, bp = single
    pka = apparent_pka(bp["pka0"], ionic, bp["z_acid"], bp["z_base"], temp_c)
    log_c = math.log10(c_mM * 1e-3)
    if form == "acid":
        return min(UNBUFFERED_PH, 0.5 * (pka - log_c))
    return max(UNBUFFERED_PH, 14.0 - 0.5 * ((14.0 - pka) - log_c))


def casteel_amis_conductivity(c_M: float, k_max: float, mu: float, a: float, b: float) -> float:
    """Casteel-Amis: ``k = k_max (c/mu)^a exp(b (c-mu)^2 - (a/mu)(c-mu))``; peaks at ``c = mu``."""
    c = _require_finite("c_M", c_M, min_value=0.0)
    _require_finite("k_max", k_max, min_value=0.0)
    _require_finite("mu", mu, min_value=0.0, strict=True)
    _require_finite("a", a, min_value=0.0, strict=True)
    _require_finite("b", b)
    if c == 0.0:
        return 0.0
    return k_max * (c / mu) ** a * math.exp(b * (c - mu) ** 2 - (a / mu) * (c - mu))


def vtf_temp_factor(temp_K: float, t_ref_K: float, B_K: float, T0_K: float) -> float:
    """VTF ratio ``exp(-B/(T-T0)) / exp(-B/(T_ref-T0))`` for a transport property."""
    t = _require_finite("temp_K", temp_K)
    tr = _require_finite("t_ref_K", t_ref_K)
    bk = _require_finite("B_K", B_K, min_value=0.0)
    t0 = _require_finite("T0_K", T0_K, min_value=0.0)
    if t <= t0 or tr <= t0:
        raise ValueError(f"temperatures must exceed T0={T0_K} K, got T={temp_K}, T_ref={t_ref_K}")
    return math.exp(-bk / (t - t0) + bk / (tr - t0))


def grunberg_nissan_viscosity(x_gly: float, eta_water: float, eta_gly: float, G12: float) -> float:
    """Grunberg-Nissan: ``ln eta = x1 ln eta1 + x2 ln eta2 + x1 x2 G12`` with ``x2 = x_gly``."""
    x = _require_finite("x_gly", x_gly, min_value=0.0)
    if x > 1.0:
        raise ValueError(f"x_gly must be within [0, 1], got {x_gly!r}")
    ew = _require_finite("eta_water", eta_water, min_value=0.0, strict=True)
    eg = _require_finite("eta_gly", eta_gly, min_value=0.0, strict=True)
    g = _require_finite("G12", G12)
    xw = 1.0 - x
    return math.exp(xw * math.log(ew) + x * math.log(eg) + xw * x * g)


def glycerol_mole_fraction(glycerol_mM: float) -> float:
    """Glycerol mole fraction of a water/glycerol mixture, assuming ideal volume additivity."""
    c_gly = _require_finite("glycerol_mM", glycerol_mM, min_value=0.0) * 1e-3
    phi = min(1.0, c_gly / GLYCEROL_NEAT_M)
    c_water = (1.0 - phi) * WATER_MOLARITY_M
    if c_gly + c_water == 0.0:
        return 0.0
    return c_gly / (c_gly + c_water)


def solution_viscosity_mPa_s(concs_mM: Mapping[str, float]) -> float:
    """Viscosity at 25 C from the glycerol content only (other solutes are dilute)."""
    gly = 0.0
    for raw_name, c in concs_mM.items():
        if validate_species(raw_name) == "glycerol":
            gly += float(c)
    p = VISCOSITY_PARAMS
    return grunberg_nissan_viscosity(glycerol_mole_fraction(gly), p["eta_water"], p["eta_glycerol"], p["G12"])


def antoine_psat_mmhg(temp_c: float) -> float:
    """Saturation vapor pressure of water (mmHg) from the Antoine equation."""
    t = _require_finite("temp_c", temp_c)
    if not 0.0 <= t <= 100.0:
        raise ValueError(f"temp_c must be within [0, 100] C, got {temp_c!r}")
    p = ANTOINE_WATER
    return 10.0 ** (p["A"] - p["B"] / (p["C"] + t))


def antoine_evaporation_ul(
    area_mm2: float,
    temp_c: float,
    duration_s: float,
    edge_factor: float = 1.0,
    k_evap: float = 1.0,
) -> float:
    """Evaporated water volume (uL), proportional to area, time, and ``P_sat(T)/P_sat(25 C)``."""
    area = _require_finite("area_mm2", area_mm2, min_value=0.0)
    dur = _require_finite("duration_s", duration_s, min_value=0.0)
    edge = _require_finite("edge_factor", edge_factor, min_value=0.0)
    k = _require_finite("k_evap", k_evap, min_value=0.0)
    rel = antoine_psat_mmhg(temp_c) / antoine_psat_mmhg(25.0)
    return EVAP_FLUX_UL_PER_MM2_S_25C * k * edge * area * dur * rel


def hagen_poiseuille_pressure_kpa(
    flow_ul_s: float,
    viscosity_mPa_s: float,
    radius_mm: float,
    length_mm: float = 12.0,
) -> float:
    """Pressure drop ``8 mu L Q / (pi r^4)`` in kPa for flow through a tip orifice."""
    q = _require_finite("flow_ul_s", flow_ul_s, min_value=0.0)
    mu = _require_finite("viscosity_mPa_s", viscosity_mPa_s, min_value=0.0, strict=True)
    r = _require_finite("radius_mm", radius_mm, min_value=0.0, strict=True)
    length = _require_finite("length_mm", length_mm, min_value=0.0, strict=True)
    # mPa*s * mm * uL/s / mm^4 = 1e-3 Pa; divide by 1e3 more for kPa.
    return 8.0 * mu * length * q / (math.pi * r**4) * 1e-6


def composition_to_mM(comp: Mapping[str, float], unit: str = "mM") -> dict[str, float]:
    """Validate ``comp`` and convert it to canonical solute concentrations in mM.

    Water is the solvent and is dropped. Volume-fraction units convert
    through the neat molarity of the liquid.
    """
    validate_composition(dict(comp), unit)
    u = normalize_unit(unit)
    out: dict[str, float] = {}
    for raw_name, val in comp.items():
        name = validate_species(raw_name)
        if name == SOLVENT:
            continue
        if u in VOL_FRAC_UNIT_FACTORS:
            c = float(val) * VOL_FRAC_UNIT_FACTORS[u] * NEAT_MOLARITY_M[name] * 1000.0
        else:
            c = float(val) * MOLAR_UNIT_FACTORS_TO_MM[u]
        if c > 0.0:
            out[name] = c
    return out
