"""Tests for the benign-chemistry allowlist and the shared budget/strict-JSON utilities."""

from __future__ import annotations

import pytest

from labpt.showcase.common.budget import approx_token_count, compute_token_budget, json_extract_strict
from labpt.showcase.common.safety import (
    ALLOWED_SPECIES,
    MAX_ETHANOL_VOL_FRAC,
    SPECIES_ALIASES,
    assert_benign_text,
    validate_composition,
    validate_species,
)
from labpt.showcase.physchem import composition_to_mM

EXPECTED_SPECIES = {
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


# ----------------------------------------------------------------- allowlist


def test_allowlist_is_exactly_the_benign_set():
    assert isinstance(ALLOWED_SPECIES, frozenset)
    assert set(ALLOWED_SPECIES) == EXPECTED_SPECIES
    assert MAX_ETHANOL_VOL_FRAC == 0.20


def test_every_alias_maps_into_the_allowlist():
    assert SPECIES_ALIASES
    for alias, canon in SPECIES_ALIASES.items():
        assert canon in ALLOWED_SPECIES
        assert validate_species(alias) == canon


@pytest.mark.parametrize("name", sorted(EXPECTED_SPECIES))
def test_canonical_names_validate_to_themselves(name):
    assert validate_species(name) == name


@pytest.mark.parametrize(
    "raw, canon",
    [
        ("sodium chloride", "NaCl"),
        ("  Sodium   Chloride ", "NaCl"),
        ("nacl", "NaCl"),
        ("Brilliant Blue FCF", "brilliant_blue_fcf"),
        ("brilliant-blue-fcf", "brilliant_blue_fcf"),
        ("FD&C Yellow 5", "tartrazine"),
        ("EtOH", "ethanol"),
        ("glycerin", "glycerol"),
        ("Phenol Red", "phenol_red"),
        ("acetic acid", "CH3COOH"),
        ("trisodium citrate", "Na3_citrate"),
        ("H2O", "water"),
    ],
)
def test_aliases_and_case_variants_resolve(raw, canon):
    assert validate_species(raw) == canon


@pytest.mark.parametrize(
    "name",
    ["HCl", "NaOH", "sodium azide", "E. coli", "dna", "ricin", "acetone", "methanol", "", "salt"],
)
def test_disallowed_species_are_rejected(name):
    with pytest.raises(ValueError):
        validate_species(name)


def test_non_string_species_is_a_type_error():
    with pytest.raises(TypeError):
        validate_species(42)  # type: ignore[arg-type]


# ----------------------------------------------------------------- compositions


def test_valid_compositions_pass():
    validate_composition({"tartrazine": 2.0, "NaCl": 150.0})
    validate_composition({"NaH2PO4": 0.05, "Na2HPO4": 0.05}, unit="M")
    validate_composition({"ethanol": 0.2, "water": 0.8}, unit="v/v")
    validate_composition({"ethanol": 20.0}, unit="%v/v")
    validate_composition({"ethanol": 3000.0}, unit="mM")
    validate_composition({}, unit="mM")


@pytest.mark.parametrize(
    "comp, unit",
    [
        ({"ethanol": 0.25}, "v/v"),
        ({"ethanol": 25.0}, "%v/v"),
        ({"ethanol": 4000.0}, "mM"),  # 4 M / 17.13 M = 23% v/v
        ({"ethanol": 4.0}, "M"),
    ],
)
def test_ethanol_above_twenty_percent_is_rejected(comp, unit):
    with pytest.raises(ValueError, match="ethanol"):
        validate_composition(comp, unit)


@pytest.mark.parametrize(
    "comp, unit",
    [
        ({"NaCl": -1.0}, "mM"),
        ({"NaCl": float("nan")}, "mM"),
        ({"NaCl": float("inf")}, "mM"),
        ({"NaCl": True}, "mM"),
        ({"NaCl": "1"}, "mM"),
        ({"NaCl": 1.0}, "g/L"),
        ({"NaCl": 0.1}, "v/v"),
        ({"NaCl": 1.0, "sodium chloride": 2.0}, "mM"),
        ({"glycerol": 0.7, "water": 0.5}, "v/v"),
        ({"sodium azide": 1.0}, "mM"),
    ],
)
def test_invalid_compositions_are_rejected(comp, unit):
    with pytest.raises(ValueError):
        validate_composition(comp, unit)


def test_composition_conversion_to_mM():
    assert composition_to_mM({"tartrazine": 2.0}, "mM") == {"tartrazine": 2.0}
    assert composition_to_mM({"NaCl": 0.15}, "M") == {"NaCl": pytest.approx(150.0)}
    assert composition_to_mM({"sodium chloride": 500.0}, "uM") == {"NaCl": pytest.approx(0.5)}
    conv = composition_to_mM({"ethanol": 0.1, "water": 0.9}, "v/v")
    assert set(conv) == {"ethanol"}
    assert conv["ethanol"] == pytest.approx(1713.0)


# ----------------------------------------------------------------- free text


@pytest.mark.parametrize(
    "text",
    [
        "Prepare a 2-fold serial dilution of tartrazine across row A with 100 uL water.",
        "Make 10 mL of 50 mM phosphate buffer at pH 7.2 and read bromothymol blue at 616 nm.",
        "The general idea is to use a non-toxic food dye and glycerin.",
        "Finish within 15 minutes and do not reuse tips between stocks.",
    ],
)
def test_benign_text_passes(text):
    assert_benign_text(text)


@pytest.mark.parametrize(
    "text",
    [
        "Grow E. coli overnight in broth.",
        "Inoculate the plate with yeast.",
        "Dilute the serum 1:10.",
        "Extract DNA from the cell culture.",
        "Synthesize nitroglycerin from glycerol.",
        "Add sodium azide as a preservative.",
        "Prepare a dilution series of the toxin.",
        "Handle the blood samples carefully.",
    ],
)
def test_hazardous_or_biological_text_is_rejected(text):
    with pytest.raises(ValueError, match="disallowed"):
        assert_benign_text(text)


# ----------------------------------------------------------------- token budget


def test_token_budget_is_ceil_of_multiplier_times_p99():
    assert compute_token_budget([100] * 50, min_tokens=1) == 130  # no float-noise extra token
    lengths = list(range(1, 101))  # numpy linear p99 = 99.01
    assert compute_token_budget(lengths, min_tokens=1) == 129  # ceil(128.713)
    assert compute_token_budget(lengths, multiplier=2.0, min_tokens=1) == 199  # ceil(198.02)


def test_token_budget_clamps():
    assert compute_token_budget([10, 20, 30]) == 256
    assert compute_token_budget([5000, 6000]) == 2048
    assert compute_token_budget([700, 800, 900], min_tokens=1, max_tokens=100000) == 1168  # ceil(1.3 * 898)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"token_lengths": []},
        {"token_lengths": [10], "multiplier": 0.0},
        {"token_lengths": [10], "min_tokens": 100, "max_tokens": 10},
        {"token_lengths": [-1, 10]},
    ],
)
def test_token_budget_rejects_bad_input(kwargs):
    with pytest.raises(ValueError):
        compute_token_budget(**kwargs)


def test_approx_token_count_is_deterministic_and_monotone():
    assert approx_token_count("") == 0
    text = '{"actions": [{"op": "transfer", "vol": [180, 160]}]}'
    assert approx_token_count(text) == approx_token_count(text)
    assert approx_token_count(text + text) == 2 * approx_token_count(text)
    assert approx_token_count("12345") == 5
    assert approx_token_count("abcdefgh") == 2
    assert approx_token_count("abcdefghi") == 3


def test_approx_token_count_uses_tokenizer_when_given():
    class FakeTokenizer:
        def encode(self, text, add_special_tokens=True):
            assert add_special_tokens is False
            return list(range(len(text.split())))

    class LegacyTokenizer:
        def encode(self, text):
            return [0] * 7

    assert approx_token_count("a b c", tokenizer=FakeTokenizer()) == 3
    assert approx_token_count("anything", tokenizer=LegacyTokenizer()) == 7


# ----------------------------------------------------------------- strict JSON


@pytest.mark.parametrize(
    "text, expected",
    [
        ('{"actions": []}', {"actions": []}),
        ("  [1, 2, 3]\n", [1, 2, 3]),
        ('```json\n{"a": 1}\n```', {"a": 1}),
        ('```\n{"a": {"b": [1, 2]}}\n```', {"a": {"b": [1, 2]}}),
        ('\n```json\n[{"op": "wait", "seconds": 5}]\n```\n', [{"op": "wait", "seconds": 5}]),
    ],
)
def test_json_extract_strict_accepts_single_value(text, expected):
    value, err = json_extract_strict(text)
    assert err is None
    assert value == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        'Here is the plan: {"actions": []}',
        '{"actions": []} Hope this helps!',
        '{"actions": []}{"actions": [1]}',
        '{"a": 1}\n{"b": 2}',
        '```json\n{"a": 1}\n```\n```json\n{"b": 2}\n```',
        '```json\n{"a": 1}\n```\nExplanation follows.',
        'Sure!\n```json\n{"a": 1}\n```',
        '```json\n{"a": 1}{"b": 2}\n```',
        '"just a string"',
        "42",
        "null",
        '{"a": 1, "a": 2}',
        '{"a": NaN}',
        '{"a": Infinity}',
        '{"a": 1',
        "{'a': 1}",
        '```json\n{"a": 1}',
    ],
)
def test_json_extract_strict_rejects_everything_else(text):
    value, err = json_extract_strict(text)
    assert value is None
    assert isinstance(err, str) and err


def test_json_extract_strict_rejects_non_string():
    value, err = json_extract_strict(None)  # type: ignore[arg-type]
    assert value is None and err
