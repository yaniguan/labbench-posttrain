"""Regression tests for posttrain/s2_hard_ir.py (#99 centrifugation g-force vs mass)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from posttrain.s2_hard_ir import build_ir

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "s2_hard"


@pytest.mark.parametrize("text, expected_xg", [
    ("Centrifuge at 5,000g for 20 s", 5000),
    ("1. Centrifuge the tube at 5,000g for 20 s to pellet the yeast cells.", 5000),
    ("1. Centrifuge at 12000 g for 10 min.", 12000),
    ("1. Spin at 5000 × g for 5 min.", 5000),
    ("1. Spin at 1000 x g for 5 min.", 1000),
    ("1. Pellet cells at 300–500g for 5 min at RT.", [300, 500]),
    ("1. Centrifuge at 12000 rpm (13000 g) for 20 min.", 13000),
    ("1. Shake at 12000 rpm (13000 g) for 5 min.", 13000),
    ("1. Centrifuge at 4 °C 20 min 18 000g.", 18000),
    ("1. Centrifuge for 10 min at > 10 000 g.", [10000, None]),
])
def test_centrifuge_g_force_spellings_s2_hard(text, expected_xg):
    steps, _ = build_ir(text)
    assert len(steps) == 1
    assert steps[0]["params"].get("speed_xg") == expected_xg
    assert "mass_mg" not in steps[0]["params"]


@pytest.mark.parametrize("text, expected_mass_mg", [
    ("Add 5 g of NaCl.", 5000),
    ("Add 20 mg of BSA.", 20),
    ("Weigh 20 mg of powder.", 20),
    ("Add 5 g NaCl to a 50 mL centrifuge tube.", 5000),
    ("Stir 5 g NaCl in 100 mL water at 300 rpm for 10 min.", 5000),
])
def test_mass_preserved_s2_hard(text, expected_mass_mg):
    steps, _ = build_ir(text)
    assert len(steps) == 1
    assert steps[0]["params"].get("mass_mg") == expected_mass_mg
    assert "speed_xg" not in steps[0]["params"]


def test_centrifuge_with_explicit_mg_keeps_both():
    steps, _ = build_ir("Centrifuge 20 mg of powder at 5,000g for 1 min.")
    assert steps == [{"action": "centrifuge", "params": {"duration_s": 60, "mass_mg": 20, "speed_xg": 5000}}]


def test_committed_s2_hard_has_no_centrifuge_mass_mg():
    for split in ("sft_train.jsonl", "sft_val.jsonl", "sft_test.jsonl"):
        path = DATA_DIR / split
        assert path.is_file()
        for line in path.open(encoding="utf-8"):
            row = json.loads(line)
            for step in json.loads(row["answer"]):
                if step["action"] == "centrifuge":
                    assert "mass_mg" not in step["params"], (
                        f"{split} {row['meta']['id']} has centrifuge mass_mg: {step}"
                    )
