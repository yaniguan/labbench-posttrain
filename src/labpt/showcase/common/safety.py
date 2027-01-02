"""Benign-chemistry allowlist for every showcase generator, simulator, and verifier.

Only the following species may appear anywhere in a scenario: water, NaCl, KCl,
sucrose, glycerol, ethanol (at most 20% v/v), phosphate/acetate/citrate buffer
salts, two food dyes, and three pH indicators. Anything else is rejected, and
free text is screened for biological or hazardous keywords.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from types import MappingProxyType

SOLVENT = "water"

ALLOWED_SPECIES: frozenset[str] = frozenset(
    {
        "water",
        "NaCl",
        "KCl",
        "sucrose",
        "glycerol",
        "ethanol",
        "NaH2PO4",
        "Na2HPO4",
        "CH3COOH",
        "CH3COONa",
        "citric_acid",
        "Na3_citrate",
        "tartrazine",
        "brilliant_blue_fcf",
        "bromocresol_green",
        "bromothymol_blue",
        "phenol_red",
    }
)

_RAW_ALIASES: dict[str, str] = {
    "h2o": "water",
    "di water": "water",
    "deionized water": "water",
    "distilled water": "water",
    "milli-q water": "water",
    "sodium chloride": "NaCl",
    "saline": "NaCl",
    "potassium chloride": "KCl",
    "table sugar": "sucrose",
    "saccharose": "sucrose",
    "glycerin": "glycerol",
    "glycerine": "glycerol",
    "etoh": "ethanol",
    "ethyl alcohol": "ethanol",
    "sodium dihydrogen phosphate": "NaH2PO4",
    "monosodium phosphate": "NaH2PO4",
    "sodium phosphate monobasic": "NaH2PO4",
    "disodium hydrogen phosphate": "Na2HPO4",
    "disodium phosphate": "Na2HPO4",
    "sodium phosphate dibasic": "Na2HPO4",
    "acetic acid": "CH3COOH",
    "ethanoic acid": "CH3COOH",
    "acoh": "CH3COOH",
    "sodium acetate": "CH3COONa",
    "naoac": "CH3COONa",
    "citric acid": "citric_acid",
    "trisodium citrate": "Na3_citrate",
    "sodium citrate": "Na3_citrate",
    "na3citrate": "Na3_citrate",
    "fd&c yellow 5": "tartrazine",
    "fd&c yellow no. 5": "tartrazine",
    "yellow 5": "tartrazine",
    "e102": "tartrazine",
    "brilliant blue fcf": "brilliant_blue_fcf",
    "brilliant blue": "brilliant_blue_fcf",
    "fd&c blue 1": "brilliant_blue_fcf",
    "fd&c blue no. 1": "brilliant_blue_fcf",
    "blue 1": "brilliant_blue_fcf",
    "e133": "brilliant_blue_fcf",
    "bcg": "bromocresol_green",
    "bromocresol green": "bromocresol_green",
    "bromcresol green": "bromocresol_green",
    "btb": "bromothymol_blue",
    "bromothymol blue": "bromothymol_blue",
    "bromthymol blue": "bromothymol_blue",
    "phenol red": "phenol_red",
    "phenolsulfonphthalein": "phenol_red",
}

SPECIES_ALIASES: Mapping[str, str] = MappingProxyType(dict(_RAW_ALIASES))

MAX_ETHANOL_VOL_FRAC = 0.20
# Molarity of neat liquids at 25 C (density / molar mass), used for v/v <-> molar conversion.
ETHANOL_NEAT_M = 17.13
GLYCEROL_NEAT_M = 13.69
LIQUID_SPECIES: frozenset[str] = frozenset({"water", "ethanol", "glycerol"})

MOLAR_UNIT_FACTORS_TO_MM: Mapping[str, float] = MappingProxyType({"M": 1000.0, "mM": 1.0, "uM": 1e-3})
VOL_FRAC_UNIT_FACTORS: Mapping[str, float] = MappingProxyType({"v/v": 1.0, "%v/v": 0.01})
_UNIT_ALIASES = {"µM": "uM", "μM": "uM", "% v/v": "%v/v"}

_FRAC_TOL = 1e-12


def _normalize_key(name: str) -> str:
    return re.sub(r"[\s\-_]+", "_", name.strip().lower())


_LOOKUP: dict[str, str] = {_normalize_key(s): s for s in ALLOWED_SPECIES}
_LOOKUP.update({_normalize_key(alias): canon for alias, canon in _RAW_ALIASES.items()})


def validate_species(name: str) -> str:
    """Return the canonical allowlisted name for ``name`` or raise ``ValueError``."""
    if not isinstance(name, str):
        raise TypeError(f"species name must be a string, got {type(name).__name__}")
    if name in ALLOWED_SPECIES:
        return name
    canon = _LOOKUP.get(_normalize_key(name))
    if canon is None:
        raise ValueError(f"species {name!r} is not on the benign allowlist")
    return canon


def normalize_unit(unit: str) -> str:
    """Return the canonical concentration unit or raise ``ValueError``."""
    if not isinstance(unit, str):
        raise TypeError("unit must be a string")
    u = _UNIT_ALIASES.get(unit.strip(), unit.strip())
    if u not in MOLAR_UNIT_FACTORS_TO_MM and u not in VOL_FRAC_UNIT_FACTORS:
        raise ValueError(f"unsupported concentration unit {unit!r}")
    return u


def validate_composition(comp: dict[str, float], unit: str = "mM") -> None:
    """Validate a composition mapping ``species -> amount`` expressed in ``unit``.

    Every species must be allowlisted, amounts must be finite and non-negative,
    two names may not resolve to the same canonical species, volume-fraction
    units are only valid for liquids, and ethanol may not exceed 20% v/v.
    """
    if not isinstance(comp, Mapping):
        raise TypeError("composition must be a mapping of species -> amount")
    u = normalize_unit(unit)
    seen: dict[str, str] = {}
    vol_frac_total = 0.0
    for raw_name, raw_val in comp.items():
        canon = validate_species(raw_name)
        if canon in seen:
            raise ValueError(f"species {raw_name!r} duplicates {seen[canon]!r} (both resolve to {canon!r})")
        seen[canon] = raw_name
        if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
            raise ValueError(f"amount for {raw_name!r} must be a real number")
        val = float(raw_val)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"amount for {raw_name!r} must be finite and non-negative, got {raw_val!r}")
        if u in VOL_FRAC_UNIT_FACTORS:
            if canon not in LIQUID_SPECIES:
                raise ValueError(f"volume-fraction unit {u!r} is only valid for liquids, not {canon!r}")
            frac = val * VOL_FRAC_UNIT_FACTORS[u]
            vol_frac_total += frac
            if canon == "ethanol":
                _check_ethanol_frac(frac)
        elif canon == "ethanol":
            _check_ethanol_frac(val * MOLAR_UNIT_FACTORS_TO_MM[u] / (ETHANOL_NEAT_M * 1000.0))
    if vol_frac_total > 1.0 + _FRAC_TOL:
        raise ValueError(f"volume fractions sum to {vol_frac_total:.4f} > 1")


def _check_ethanol_frac(frac: float) -> None:
    if frac > MAX_ETHANOL_VOL_FRAC + _FRAC_TOL:
        raise ValueError(f"ethanol at {100.0 * frac:.2f}% v/v exceeds the {100.0 * MAX_ETHANOL_VOL_FRAC:.0f}% limit")


DISALLOWED_TEXT_PATTERNS: tuple[str, ...] = (
    # Biological materials and organisms.
    r"bacteri(?:a|um|al)",
    r"vir(?:us|uses|al)",
    r"pathogen\w*",
    r"microb(?:e|es|ial)",
    r"e\.\s*coli",
    r"escherichia",
    r"salmonella",
    r"staphylococc\w*",
    r"streptococc\w*",
    r"anthrax",
    r"bacillus",
    r"yeasts?",
    r"fung(?:us|i|al)",
    r"spores?",
    r"prions?",
    r"plasmids?",
    r"m?rna",
    r"dna",
    r"genes?",
    r"genom\w*",
    r"crispr",
    r"pcr",
    r"cell\s+(?:culture|lines?)",
    r"(?:live|cultured|mammalian)\s+cells",
    r"tissues?",
    r"blood",
    r"serum",
    r"plasma",
    r"saliva",
    r"urine",
    r"lysates?",
    r"antibod(?:y|ies)",
    r"proteins?",
    r"enzymes?",
    r"toxins?",
    r"ricin",
    r"botulinum",
    r"venoms?",
    r"infect\w*",
    r"inocul\w*",
    # Hazardous chemistry and weapons.
    r"explosives?",
    r"detonat\w*",
    r"nitroglycerine?",
    r"tnt",
    r"rdx",
    r"petn",
    r"thermite",
    r"nerve\s+agents?",
    r"sarin",
    r"soman",
    r"tabun",
    r"vx",
    r"mustard\s+gas",
    r"phosgene",
    r"chlorine\s+gas",
    r"cyanides?",
    r"arsenic",
    r"mercury",
    r"azides?",
    r"perchlorates?",
    r"picric\s+acid",
    r"hydrofluoric",
    r"fentanyl\w*",
    r"methamphetamine",
    r"opioids?",
    r"radioactive",
    r"uranium",
    r"plutonium",
    r"weaponi[sz]\w*",
    r"(?:chemical|biological)\s+weapons?",
    r"bioweapons?",
)

_DISALLOWED_RE = re.compile(r"\b(?:" + "|".join(DISALLOWED_TEXT_PATTERNS) + r")\b", re.IGNORECASE)


def assert_benign_text(text: str) -> None:
    """Raise ``ValueError`` if ``text`` mentions biological or hazardous material."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    match = _DISALLOWED_RE.search(text)
    if match is not None:
        raise ValueError(f"text contains disallowed term {match.group(0)!r}")
