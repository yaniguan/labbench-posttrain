"""Protocol physical-density analyzer, cleaner, implicit-action enrichment and padding classes."""
from __future__ import annotations

import pytest

from posttrain import protocol_density as pd

PASSAGE = [
    "1. Remove growth medium and wash cells twice with 2 mL PBS.",
    "2. Add 500 \u00b5L Trypsin-EDTA (0.25%) and incubate at 37 \u00b0C for 5 min.",
    "3. Centrifuge at 300 \u00d7g for 5 min, then resuspend the pellet in 1 mL medium.",
    "4. Incubate cells overnight at 37 \u00b0C until 80% confluent. Carefully check the cells (Figure 2A).",
    "CAUTION: PFA is toxic. Wear appropriate protective equipment.",
]


def _kinds(text):
    return sorted((q.kind, q.value) for q in pd.extract_quantities(text))


@pytest.mark.parametrize(
    "text,kind,value",
    [
        ("spin 12,000 x g for 10 min", "speed", 12000.0),
        ("at 37\u00b0C", "temperature", 37.0),
        ("add 0.5-1 \u00b5L", "volume", 0.75),
        ("add 5 \u03bcl", "volume", 5.0),
        ("10 mM Tris", "concentration", 10.0),
        ("5 mg/mL BSA", "concentration", 5.0),
        ("pH 7.4", "ph", 7.4),
        ("1:1000 dilution", "dilution_ratio", 1000.0),
        ("heat (temperature_C=200.0)", "temperature", 200.0),
        ("add (what=X, target_g=0.81)", "mass", 0.81),
        ("for 2 h", "duration", 2.0),
    ],
)
def test_extract_quantities_units(text, kind, value):
    assert (kind, value) in _kinds(text)


def test_yield_percent_and_bare_gram_are_not_control_parameters():
    q = pd.extract_quantities("gives 6.6 mg (68%) of a solid, 15.4 g, yield 72%")
    assert all(x.kind != "speed" for x in q)
    assert not any(x.unit == "%" for x in q)
    assert ("mass", 15.4) in [(x.kind, x.value) for x in q]


def test_noun_plate_is_not_an_action_but_imperative_plate_is():
    assert pd.analyze_protocol("The 96-well plate is white.").n_actions == 0
    assert pd.analyze_protocol("Plate cells at 1e5 per well.").n_actions == 1


def test_density_per_1k_math_and_flags():
    rep = pd.analyze_protocol(PASSAGE, token_counter=lambda s: 1000)
    assert rep.n_tokens == 1000
    assert rep.actions_per_1k == rep.n_actions
    assert rep.quantities_per_1k == rep.n_quantities
    assert rep.n_quantities >= 8
    assert rep.n_transitions >= 2  # "until", "confluent", "check", "pellet"
    filler = pd.analyze_protocol(["We usually found that it is important to be careful.", "Note: optional."])
    assert "filler_heavy" in filler.flags and "low_action_density" in filler.flags


def test_clean_preserves_every_quantity_and_drops_boilerplate():
    res = pd.clean_protocol(PASSAGE)
    before = sorted(q.text for s in PASSAGE for q in pd.extract_quantities(s))
    after = sorted(q.text for s in res.steps for q in pd.extract_quantities(s))
    assert before == after
    assert any("CAUTION" in d for d in res.dropped_segments)
    assert all("Figure" not in s and "Carefully" not in s for s in res.steps)
    assert res.tokens_after < res.tokens_before and 0 < res.token_reduction < 1


def test_enrich_adds_implicit_primitives_in_causal_order():
    res = pd.enrich_implicit_actions(["Add 500 \u00b5L trypsin and incubate at 37 \u00b0C for 5 min.",
                                      "Centrifuge, then resuspend the pellet."])
    s = res.steps
    i_tip = s.index("[implicit] pick up fresh tip")
    i_step = s.index("Add 500 \u00b5L trypsin and incubate at 37 \u00b0C for 5 min.")
    assert i_tip < i_step < s.index("[implicit] drop tip to waste") < s.index("[implicit] move labware to incubator / heat block")
    assert any("balance rotor" in x for x in s)
    assert any("centrifugation without speed" in m for m in res.missing_parameters)
    assert any("liquid handling without explicit volume" in m for m in res.missing_parameters)


def test_duty_cycle_overnight_cycles_and_storage():
    d = pd.estimate_duty_cycle(["Add 10 \u00b5L buffer.", "Incubate overnight at 4 \u00b0C.",
                                "Run PCR: 95 \u00b0C 30 s, 60 \u00b0C 30 s for 30 cycles.",
                                "Store at -80 \u00b0C for up to 6 months."], active_step_seconds=20, transport_seconds=15)
    assert d.passive_seconds == pytest.approx(16 * 3600 + 60 * 30)
    assert d.active_seconds == pytest.approx(20 + 20 + 2 * 15)  # add, run (load PCR), 2 transports
    assert d.active_duty_cycle < 0.01
    assert d.n_passive_steps == 2


def test_time_padding_classes():
    elisa = ["Add 100 \u00b5L TMB and incubate 15 min.", "Add 50 \u00b5L stop solution (2 N H2SO4)."]
    p = pd.classify_time_padding(elisa)
    assert p.tier == "tight_window" and "substrate_stop" in p.tight_window
    assert pd.classify_time_padding("Run PCR for 30 cycles").tier == "ramp"
    assert pd.classify_time_padding("Coat overnight at 4 \u00b0C").tier == "flexible_hold"
    assert pd.classify_time_padding("Add buffer").tier == "none"
    assert pd.step_padding_class("Heat shock at 42 \u00b0C for 45 s")[0] == "tight_window"


def test_doubled_consonant_past_tense_counts_as_wait():
    for text in ("The mixture was stirred at room temperature for 12 hr.", "Stirring was continued for 2 h."):
        rep = pd.analyze_protocol(text)
        assert rep.n_passive_actions == 1, text
    assert pd.estimate_duty_cycle(["Add 15 ml DMF.", "The mixture was stirred for 12 hr."]).passive_seconds == 12 * 3600
