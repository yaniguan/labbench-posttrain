"""Tests for the labware helpers and the deterministic liquid-handling simulator."""

from __future__ import annotations

import copy

import pytest

from labpt.showcase import physchem as pc
from labpt.showcase.labware import (
    LABWARE,
    PIPETTES,
    delivered_volume_ul,
    get_labware,
    get_pipette,
    list_wells,
    parse_well_ref,
    split_volume,
    well_path_length_cm,
)
from labpt.showcase.liquid_sim import (
    TOPUP_S,
    DeckState,
    SimResult,
    build_deck_state,
    execute_actions,
    hard_violation_gate,
    simulate_actions,
)

P20, P300, P1000 = PIPETTES["p20_single"], PIPETTES["p300_single"], PIPETTES["p1000_single"]
PLATE96 = LABWARE["corning_96_wellplate_360ul"]

TARTRAZINE_MM = 2.0


def make_deck() -> dict:
    return {
        "slots": {
            "1": {
                "labware": "nest_12_reservoir_15ml",
                "contents": {
                    "A1": {"species": {"tartrazine": TARTRAZINE_MM}, "unit": "mM", "vol_ul": 8000},
                    "A2": {"species": {}, "unit": "mM", "vol_ul": 12000},
                    "A3": {"species": {"brilliant_blue_fcf": 0.5}, "unit": "mM", "vol_ul": 8000},
                    "A4": {"species": {"NaH2PO4": 50.0, "Na2HPO4": 50.0}, "unit": "mM", "vol_ul": 8000},
                    "A5": {"species": {"water": 1.0}, "unit": "v/v", "vol_ul": 600},
                },
            },
            "2": {"labware": "corning_96_wellplate_360ul"},
            "3": {"labware": "opentrons_24_tuberack_1500ul"},
        }
    }


PIPETTES_CFG = {"left": "p20_single", "right": "p300_single"}
TIPRACKS_CFG = {"left": ["slot4"], "right": ["slot5"]}
LIMITS = {"time_s": 7200, "max_tips": 200}


def run(actions, *, deck=None, pipettes=None, tipracks=None, limits=None, faults=None, max_primitives=None) -> SimResult:
    return simulate_actions(
        deck or make_deck(),
        pipettes or PIPETTES_CFG,
        tipracks or TIPRACKS_CFG,
        LIMITS if limits is None else limits,
        actions,
        latent_faults=faults,
        max_primitives=max_primitives,
    )


def assert_conserved(state: DeckState, tol: float = 1e-9) -> None:
    vol_res, mol_res = state.conservation_residuals()
    assert abs(vol_res) <= tol * max(1.0, state.initial_volume_ul)
    for s, r in mol_res.items():
        assert abs(r) <= tol * max(1e-6, state.initial_moles_umol.get(s, 0.0) + state.external_added_umol.get(s, 0.0)), s


def ops(result: SimResult, op: str) -> list[dict]:
    return [r for r in result.trace if r["op"] == op]


# ----------------------------------------------------------------- labware helpers


def test_list_wells_order_and_counts():
    wells96 = list_wells(PLATE96)
    assert len(wells96) == 96 and len(set(wells96)) == 96
    assert wells96[:3] == ["A1", "B1", "C1"] and wells96[8] == "A2" and wells96[-1] == "H12"
    wells384 = list_wells(LABWARE["corning_384_wellplate_112ul"])
    assert len(wells384) == 384 and wells384[-1] == "P24"
    assert list_wells(LABWARE["nest_12_reservoir_15ml"]) == [f"A{i}" for i in range(1, 13)]
    assert len(list_wells(LABWARE["opentrons_24_tuberack_1500ul"])) == 24


@pytest.mark.parametrize(
    "ref, expected",
    [("2:A1", ("2", "A1")), ("slot2:a01", ("2", "A1")), (" 11 : H12 ", ("11", "H12")), ("3:p24", ("3", "P24"))],
)
def test_parse_well_ref(ref, expected):
    assert parse_well_ref(ref) == expected


@pytest.mark.parametrize("ref", ["A1", "2-A1", "2:A1:B1", "x:A1", "2:1A", "0:A1", "2:", 7])
def test_parse_well_ref_rejects_malformed(ref):
    with pytest.raises(ValueError):
        parse_well_ref(ref)


def test_path_length_and_catalog_aliases():
    assert well_path_length_cm(PLATE96, 200.0) == pytest.approx(200.0 / 36.96 / 10.0)
    assert well_path_length_cm(PLATE96, 0.0) == 0.0
    with pytest.raises(ValueError):
        well_path_length_cm(LABWARE["tiprack_20ul"], 10.0)
    assert get_labware("corning_96_wellplate_360ul_flat") is PLATE96
    assert get_pipette("p300_single_gen2") is P300
    for spec in PIPETTES.values():
        assert LABWARE[spec.tiprack].max_vol_ul == spec.max_tip_ul
    with pytest.raises(KeyError):
        get_labware("mystery_plate")


def test_split_volume_matches_opentrons_semantics():
    assert split_volume(250.0, 300.0) == [250.0]
    assert split_volume(310.0, 300.0) == [155.0, 155.0]
    assert split_volume(650.0, 300.0) == [300.0, 175.0, 175.0]
    assert split_volume(1000.0, 300.0) == [300.0, 300.0, 200.0, 200.0]
    assert split_volume(45.0, 20.0) == [20.0, 12.5, 12.5]
    for v in (1.0, 33.3, 299.9, 300.0, 301.0, 999.0, 1234.5):
        parts = split_volume(v, 300.0)
        assert sum(parts) == pytest.approx(v)
        assert max(parts) <= 300.0
    with pytest.raises(ValueError):
        split_volume(0.0, 300.0)


def test_accuracy_model_p1000_vs_p20_at_2ul():
    err_p20 = delivered_volume_ul(P20, 2.0) / 2.0 - 1.0
    err_p1000 = delivered_volume_ul(P1000, 2.0) / 2.0 - 1.0
    assert err_p20 == pytest.approx(P20.eps0 + P20.k_err * 20.0 / 2.0)
    assert err_p1000 == pytest.approx(P1000.eps0 + P1000.k_err * 1000.0 / 2.0)
    assert err_p20 < 0.03
    assert err_p1000 > 50 * err_p20
    assert delivered_volume_ul(P300, 100.0, cal_factor=1.05, clog_factor=0.5) == pytest.approx(
        100.0 * (1 + P300.error_frac(100.0)) * 1.05 * 0.5
    )
    assert delivered_volume_ul(P300, 0.0) == 0.0
    # Error shrinks as the stroke approaches the pipette maximum.
    errs = [P300.error_frac(v) for v in (20.0, 50.0, 100.0, 300.0)]
    assert errs == sorted(errs, reverse=True)


def test_accuracy_in_simulator_rewards_the_right_pipette():
    deck = make_deck()
    pipettes = {"left": "p20_single", "right": "p1000_single"}
    tipracks = {"left": ["4"], "right": ["5"]}
    good = run([{"op": "transfer", "pipette": "left", "src": "1:A1", "dst": "2:A1", "vol": 2}], deck=deck, pipettes=pipettes, tipracks=tipracks)
    bad = run([{"op": "transfer", "pipette": "right", "src": "1:A1", "dst": "2:A1", "vol": 2}], deck=deck, pipettes=pipettes, tipracks=tipracks)
    assert good.n_hard_violations == 0
    assert good.well_volumes()["2:A1"] == pytest.approx(delivered_volume_ul(P20, 2.0))
    assert bad.violation_kinds() == ["pipette_range"]
    assert bad.well_volumes()["2:A1"] == pytest.approx(delivered_volume_ul(P1000, 2.0))
    assert abs(bad.well_volumes()["2:A1"] / 2.0 - 1) > 10 * abs(good.well_volumes()["2:A1"] / 2.0 - 1)


# ----------------------------------------------------------------- conservation


def serial_dilution_actions() -> list[dict]:
    return [
        {"op": "transfer", "pipette": "right", "src": "1:A2", "dst": ["2:A1", "2:A2", "2:A3", "2:A4"], "vol": 100, "new_tip": "once"},
        {"op": "transfer", "pipette": "right", "src": "1:A1", "dst": "2:A1", "vol": 100, "mix_after": {"reps": 3, "vol": 100}},
        {
            "op": "transfer",
            "pipette": "right",
            "src": ["2:A1", "2:A2", "2:A3"],
            "dst": ["2:A2", "2:A3", "2:A4"],
            "vol": 100,
            "new_tip": "always",
            "mix_after": [3, 100],
        },
    ]


def test_serial_dilution_conserves_volume_and_moles_exactly():
    res = run(serial_dilution_actions())
    assert res.n_hard_violations == 0 and res.gate == 1.0
    assert res.contamination_events == []
    assert_conserved(res.state, tol=1e-12)
    moles = res.state.inventory_moles_umol()
    assert moles["tartrazine"] == pytest.approx(TARTRAZINE_MM * 8000 * 1e-3, rel=1e-13)
    concs = res.well_concs_mM()
    for i, expected in enumerate([1.0, 0.5, 0.25, 0.125], start=1):
        assert concs[f"2:A{i}"]["tartrazine"] == pytest.approx(expected, rel=1e-12)
    assert res.tips_used == 5
    assert res.state.reagent_used_ul == pytest.approx(5 * delivered_volume_ul(P300, 100.0))


def test_every_primitive_conserves_against_initial_inventory():
    actions = serial_dilution_actions()
    state = build_deck_state(make_deck(), PIPETTES_CFG, TIPRACKS_CFG, LIMITS)
    for n in range(1, 40):
        snap = state.copy()
        execute_actions(snap, actions, max_primitives=n)
        assert_conserved(snap, tol=1e-12)


def test_dispense_partial_fraction_and_tip_residue_to_waste():
    actions = [
        {"op": "pick_up_tip", "pipette": "right"},
        {"op": "aspirate", "pipette": "right", "src": "1:A1", "vol": 200},
        {"op": "dispense", "pipette": "right", "dst": "2:A1", "vol": 50},
        {"op": "dispense", "pipette": "right", "dst": "2:A2", "vol": 100},
        {"op": "drop_tip", "pipette": "right"},
    ]
    res = run(actions)
    assert res.n_hard_violations == 0
    drawn = delivered_volume_ul(P300, 200.0)
    vols = res.well_volumes()
    assert vols["2:A1"] == pytest.approx(drawn * 0.25)
    assert vols["2:A2"] == pytest.approx(drawn * 0.5)
    assert res.state.waste_ul == pytest.approx(drawn * 0.25)
    assert res.state.waste_umol["tartrazine"] == pytest.approx(drawn * 0.25 * TARTRAZINE_MM * 1e-3)
    assert_conserved(res.state, tol=1e-12)


# ----------------------------------------------------------------- macros


def test_multi_stroke_transfer_splits_and_delivers():
    res = run([{"op": "transfer", "pipette": "right", "src": "1:A2", "dst": "3:A1", "vol": 650}])
    asp = ops(res, "aspirate")
    assert [r["vol_requested"] for r in asp] == [300.0, 175.0, 175.0]
    assert res.n_hard_violations == 0
    assert res.well_volumes()["3:A1"] == pytest.approx(sum(delivered_volume_ul(P300, v) for v in (300, 175, 175)))
    assert res.tips_used == 1

    res = run([{"op": "transfer", "pipette": "right", "src": "1:A2", "dst": "3:A1", "vol": 310, "new_tip": "always"}])
    assert [r["vol_requested"] for r in ops(res, "aspirate")] == [155.0, 155.0]
    assert res.n_hard_violations == 0 and res.tips_used == 2

    res = run([{"op": "transfer", "pipette": "left", "src": "1:A2", "dst": "2:A1", "vol": 45}])
    assert [r["vol_requested"] for r in ops(res, "aspirate")] == [20.0, 12.5, 12.5]
    assert res.n_hard_violations == 0


def test_distribute_chunks_by_capacity():
    res = run([{"op": "distribute", "pipette": "right", "src": "1:A2", "dst": ["2:A1", "2:A2", "2:A3", "2:A4"], "vol": 100}])
    assert [r["vol_requested"] for r in ops(res, "aspirate")] == [300.0, 100.0]
    assert len(ops(res, "dispense")) == 4
    assert res.n_hard_violations == 0 and res.tips_used == 1
    vols = res.well_volumes()
    per = delivered_volume_ul(P300, 300.0) / 3
    for w in ("2:A1", "2:A2", "2:A3"):
        assert vols[w] == pytest.approx(per)
    assert vols["2:A4"] == pytest.approx(delivered_volume_ul(P300, 100.0))
    assert_conserved(res.state)


def test_transfer_new_tip_never_requires_loaded_tip():
    res = run([{"op": "transfer", "pipette": "right", "src": "1:A2", "dst": "2:A1", "vol": 50, "new_tip": "never"}])
    assert res.violation_kinds() == ["no_tip"]
    assert ops(res, "aspirate") == []


# ----------------------------------------------------------------- contamination


def test_cross_contamination_reusing_tip_into_another_stock():
    actions = [
        {"op": "pick_up_tip", "pipette": "right"},
        {"op": "aspirate", "pipette": "right", "src": "1:A1", "vol": 50},
        {"op": "dispense", "pipette": "right", "dst": "2:A1"},
        {"op": "aspirate", "pipette": "right", "src": "1:A2", "vol": 50},
        {"op": "dispense", "pipette": "right", "dst": "2:A2"},
        {"op": "drop_tip", "pipette": "right"},
    ]
    res = run(actions)
    assert res.violation_kinds() == ["cross_contamination"]
    (event,) = res.contamination_events
    assert event["well"] == "1:A2" and event["foreign_species"] == ["tartrazine"]


def test_no_contamination_with_fresh_tips_per_stock():
    actions = [
        {"op": "transfer", "pipette": "right", "src": "1:A1", "dst": "2:A1", "vol": 50, "new_tip": "always"},
        {"op": "transfer", "pipette": "right", "src": "1:A2", "dst": "2:A2", "vol": 50, "new_tip": "always"},
        {"op": "transfer", "pipette": "right", "src": "1:A1", "dst": "2:A3", "vol": 50, "new_tip": "once"},
    ]
    res = run(actions)
    assert res.n_hard_violations == 0 and res.contamination_events == []


def test_contamination_from_touching_dye_well_then_returning_to_diluent():
    actions = [
        {"op": "transfer", "pipette": "right", "src": "1:A1", "dst": "2:B1", "vol": 50},
        {"op": "transfer", "pipette": "right", "src": "1:A2", "dst": ["2:B1", "2:C1"], "vol": 50, "new_tip": "once"},
    ]
    res = run(actions)
    assert res.violation_kinds() == ["cross_contamination"]
    assert res.contamination_events[0]["well"] == "1:A2"


def test_contamination_when_one_tip_spans_two_dye_stocks():
    res = run([{"op": "transfer", "pipette": "right", "src": ["1:A1", "1:A3"], "dst": ["2:A1", "2:A2"], "vol": 50}])
    assert res.violation_kinds() == ["cross_contamination"]
    assert res.contamination_events[0]["foreign_species"] == ["tartrazine"]


# ----------------------------------------------------------------- hard violations


def test_dead_volume_violation_limits_draw():
    actions = [
        {"op": "transfer", "pipette": "right", "src": "1:A5", "dst": "2:A1", "vol": 200},
        {"op": "transfer", "pipette": "right", "src": "1:A5", "dst": "2:A2", "vol": 200},
    ]
    res = run(actions)
    assert res.violation_kinds() == ["dead_volume"]
    dead = LABWARE["nest_12_reservoir_15ml"].dead_vol_ul
    vols = res.well_volumes()
    assert vols["1:A5"] == pytest.approx(dead)
    assert vols["2:A2"] == pytest.approx(600.0 - delivered_volume_ul(P300, 200.0) - dead)
    first, second = ops(res, "aspirate")
    assert second["vol_actual"] < second["vol_requested"]
    assert second["pressure_peak_kPa"] < first["pressure_peak_kPa"]
    assert_conserved(res.state)


def test_overfill_violation_keeps_liquid_conserved():
    actions = [
        {"op": "transfer", "pipette": "right", "src": "1:A2", "dst": "2:A1", "vol": 200},
        {"op": "transfer", "pipette": "right", "src": "1:A2", "dst": "2:A1", "vol": 200},
    ]
    res = run(actions)
    assert res.violation_kinds() == ["overfill"]
    assert res.well_volumes()["2:A1"] > PLATE96.max_vol_ul
    assert_conserved(res.state)


def test_pipette_range_violations():
    below = run(
        [
            {"op": "pick_up_tip", "pipette": "right"},
            {"op": "aspirate", "pipette": "right", "src": "1:A2", "vol": 5},
            {"op": "dispense", "pipette": "right", "dst": "2:A1"},
        ]
    )
    assert below.violation_kinds() == ["pipette_range"]
    assert below.well_volumes()["2:A1"] == pytest.approx(delivered_volume_ul(P300, 5.0))

    above = run(
        [
            {"op": "pick_up_tip", "pipette": "left"},
            {"op": "aspirate", "pipette": "left", "src": "1:A2", "vol": 25},
        ]
    )
    assert above.violation_kinds() == ["pipette_range"]
    assert above.state.pipettes["left"].tip.vol_ul == 0.0

    partial = run([{"op": "distribute", "pipette": "right", "src": "1:A2", "dst": ["2:A1", "2:A2", "2:A3", "2:A4"], "vol": 5}])
    assert partial.violation_kinds().count("pipette_range") == 3


def test_tip_capacity_violation():
    res = run(
        [
            {"op": "pick_up_tip", "pipette": "right"},
            {"op": "aspirate", "pipette": "right", "src": "1:A2", "vol": 200},
            {"op": "aspirate", "pipette": "right", "src": "1:A2", "vol": 200},
        ]
    )
    assert res.violation_kinds() == ["tip_capacity"]


def test_tip_exhaustion_from_missing_positions():
    rack_wells = list_wells(LABWARE["tiprack_300ul"])
    tipracks = {"left": ["4"], "right": [{"slot": "5", "missing": rack_wells[2:]}]}
    res = run(
        [{"op": "transfer", "pipette": "right", "src": "1:A2", "dst": ["2:A1", "2:A2", "2:A3"], "vol": 50, "new_tip": "always"}],
        tipracks=tipracks,
    )
    assert res.violation_kinds() == ["tips_exhausted"]
    assert res.tips_used == 2
    assert "2:A3" not in res.well_volumes()


def test_tip_exhaustion_after_skip_tips():
    actions = [
        {"op": "skip_tips", "pipette": "left", "n": 95},
        {"op": "pick_up_tip", "pipette": "left"},
        {"op": "drop_tip", "pipette": "left"},
        {"op": "pick_up_tip", "pipette": "left"},
    ]
    res = run(actions)
    assert res.violation_kinds() == ["tips_exhausted"]
    assert res.tips_used == 1


def test_budget_violations_and_gate():
    res = run(
        [
            {"op": "transfer", "pipette": "right", "src": "1:A2", "dst": ["2:A1", "2:A2"], "vol": 50, "new_tip": "always"},
            {"op": "wait", "seconds": 1000},
        ],
        limits={"time_s": 900, "max_tips": 1},
    )
    assert sorted(res.violation_kinds()) == ["time_budget", "tip_budget"]
    assert res.gate == pytest.approx(0.09)


def test_hard_violation_gate_formula():
    assert hard_violation_gate(0) == 1.0
    assert hard_violation_gate(1) == pytest.approx(0.3)
    assert hard_violation_gate(3) == pytest.approx(0.027)
    for n in range(8):
        assert hard_violation_gate(n) == pytest.approx(0.3**n)
    with pytest.raises(ValueError):
        hard_violation_gate(-1)


@pytest.mark.parametrize(
    "action, kind",
    [
        ({"op": "teleport", "pipette": "right"}, "invalid_action"),
        ({"op": ["aspirate"]}, "invalid_action"),
        ("aspirate everything", "invalid_action"),
        ({"op": "wait", "seconds": 5, "note": "extra"}, "invalid_action"),
        ({"op": "aspirate", "pipette": "right", "src": "1:A1"}, "invalid_action"),
        ({"op": "transfer", "pipette": "right", "src": "9:A1", "dst": "2:A1", "vol": 50}, "unknown_location"),
        ({"op": "transfer", "pipette": "right", "src": "1:A1", "dst": "2:Z99", "vol": 50}, "unknown_location"),
        ({"op": "transfer", "pipette": "middle", "src": "1:A1", "dst": "2:A1", "vol": 50}, "unknown_pipette"),
        ({"op": "transfer", "pipette": "right", "src": "1:A1", "dst": "2:A1", "vol": -5}, "invalid_action"),
        ({"op": "transfer", "pipette": "right", "src": "1:A1", "dst": "2:A1", "vol": 50, "new_tip": "sometimes"}, "invalid_action"),
        ({"op": "aspirate", "pipette": "right", "src": "1:A1", "vol": 50}, "no_tip"),
        ({"op": "drop_tip", "pipette": "right"}, "no_tip"),
        ({"op": "set_temp", "celsius": 37}, "unknown_location"),
        ({"op": "read_abs", "well": "2:A1", "wavelength_nm": 50}, "invalid_action"),
    ],
)
def test_malformed_actions_are_counted_not_raised(action, kind):
    res = run([action])
    assert res.violation_kinds()[0] == kind


def test_invalid_configs_raise():
    deck = make_deck()
    deck["slots"]["1"]["contents"]["A6"] = {"species": {"sodium azide": 1.0}, "vol_ul": 100}
    with pytest.raises(ValueError):
        build_deck_state(deck, PIPETTES_CFG, TIPRACKS_CFG)
    deck = make_deck()
    deck["slots"]["1"]["contents"]["A6"] = {"species": {"ethanol": 0.3}, "unit": "v/v", "vol_ul": 100}
    with pytest.raises(ValueError, match="ethanol"):
        build_deck_state(deck, PIPETTES_CFG, TIPRACKS_CFG)
    with pytest.raises(ValueError):
        build_deck_state(make_deck(), {"left": "p20_single"}, {"left": [{"slot": "4", "labware": "tiprack_300ul"}]})
    with pytest.raises(ValueError):
        build_deck_state({"slots": {"1": {"labware": "mystery_plate"}}}, PIPETTES_CFG, TIPRACKS_CFG)
    with pytest.raises(ValueError):
        build_deck_state(make_deck(), {"left": "p2000_single"}, {})
    with pytest.raises(ValueError):
        build_deck_state(make_deck(), PIPETTES_CFG, {"left": ["slot1"]})
    with pytest.raises(ValueError):
        build_deck_state(make_deck(), PIPETTES_CFG, TIPRACKS_CFG, latent_faults={"gremlins": True})


# ----------------------------------------------------------------- readouts


def test_read_abs_matches_beer_lambert_and_saturates():
    actions = [
        {"op": "transfer", "pipette": "right", "src": "1:A2", "dst": "2:A1", "vol": 190},
        {"op": "transfer", "pipette": "left", "src": "1:A1", "dst": "2:A1", "vol": 2},
        {"op": "read_abs", "well": "2:A1", "wavelength_nm": 427},
        {"op": "transfer", "pipette": "right", "src": "1:A1", "dst": "2:B1", "vol": 200},
        {"op": "read_abs", "well": "2:B1", "wavelength_nm": 427},
    ]
    res = run(actions)
    assert res.n_hard_violations == 0
    w = res.state.well("2:A1")
    expected = pc.beer_lambert_abs(w.conc_mM(), well_path_length_cm(PLATE96, w.vol_ul), 427.0, ph=7.0)
    assert res.state.abs_readings["2:A1"] == pytest.approx(expected)
    assert 0.1 < expected < 1.5
    assert res.state.abs_readings["2:B1"] == 3.0  # reader saturation clip


def test_read_ph_of_phosphate_buffer():
    res = run(
        [
            {"op": "transfer", "pipette": "right", "src": "1:A4", "dst": "2:A1", "vol": 200},
            {"op": "read_ph", "well": "2:A1"},
        ]
    )
    concs = {"NaH2PO4": 50.0, "Na2HPO4": 50.0}
    assert res.state.ph_readings["2:A1"] == pytest.approx(pc.solution_ph(concs))
    assert 6.6 < res.state.ph_readings["2:A1"] < 7.2
    assert ops(res, "read_ph")[0]["ph_reads"] == {"2:A1": res.state.ph_readings["2:A1"]}


def test_clock_accumulates_primitive_durations():
    res = run([{"op": "transfer", "pipette": "right", "src": "1:A2", "dst": "2:A1", "vol": 100}])
    expected = 4.0 + 2 * (P300.overhead_s + 100.0 / P300.flow_rate_ul_s) + 3.0
    assert res.clock_s == pytest.approx(expected)
    assert [r["clock_s"] for r in res.trace] == sorted(r["clock_s"] for r in res.trace)


# ----------------------------------------------------------------- latent faults and recovery


CLOG = {"clog": {"pipette": "left", "clog_factor": 0.7, "onset_step": 0}}


def test_clog_reduces_delivery_raises_pressure_and_replace_tip_fixes_it():
    actions = [
        {"op": "pick_up_tip", "pipette": "left"},
        {"op": "aspirate", "pipette": "left", "src": "1:A2", "vol": 10},
        {"op": "dispense", "pipette": "left", "dst": "2:A1"},
        {"op": "replace_tip", "pipette": "left"},
        {"op": "aspirate", "pipette": "left", "src": "1:A2", "vol": 10},
        {"op": "dispense", "pipette": "left", "dst": "2:A2"},
        {"op": "drop_tip", "pipette": "left"},
    ]
    res = run(actions, faults=CLOG)
    assert res.n_hard_violations == 0
    vols = res.well_volumes()
    assert vols["2:A1"] == pytest.approx(0.7 * delivered_volume_ul(P20, 10.0))
    assert vols["2:A2"] == pytest.approx(delivered_volume_ul(P20, 10.0))
    clogged, clean = ops(res, "aspirate")
    assert clogged["pressure_peak_kPa"] / clean["pressure_peak_kPa"] == pytest.approx(1 / 0.7)
    assert res.tips_used == 2
    assert_conserved(res.state)


def test_snapshot_at_failure_point_keeps_latent_fault_active():
    protocol = [
        {"op": "pick_up_tip", "pipette": "left"},
        {"op": "aspirate", "pipette": "left", "src": "1:A2", "vol": 10},
        {"op": "dispense", "pipette": "left", "dst": "2:A1"},
        {"op": "aspirate", "pipette": "left", "src": "1:A2", "vol": 10},
        {"op": "dispense", "pipette": "left", "dst": "2:A2"},
    ]
    snap = run(protocol, faults=CLOG, max_primitives=3)
    assert snap.stopped_early
    assert len(snap.trace) == 3
    assert "2:A2" not in snap.well_volumes()

    unpatched = snap.state.copy()
    execute_actions(unpatched, protocol[3:])
    patched = snap.state.copy()
    execute_actions(patched, [{"op": "replace_tip", "pipette": "left"}] + protocol[3:])

    assert unpatched.well("2:A2").vol_ul == pytest.approx(0.7 * delivered_volume_ul(P20, 10.0))
    assert patched.well("2:A2").vol_ul == pytest.approx(delivered_volume_ul(P20, 10.0))
    assert "2:A2" not in snap.well_volumes()  # branches do not alias the snapshot


def test_calibration_offset_and_recalibrate():
    faults = {"cal_offset": {"pipette": "right", "factor": 1.05}}
    actions = [
        {"op": "transfer", "pipette": "right", "src": "1:A2", "dst": "2:A1", "vol": 100},
        {"op": "recalibrate", "pipette": "right", "factor": 1 / 1.05},
        {"op": "transfer", "pipette": "right", "src": "1:A2", "dst": "2:A2", "vol": 100},
    ]
    res = run(actions, faults=faults)
    assert res.n_hard_violations == 0
    nominal = delivered_volume_ul(P300, 100.0)
    assert res.well_volumes()["2:A1"] == pytest.approx(1.05 * nominal)
    assert res.well_volumes()["2:A2"] == pytest.approx(nominal)
    bad = run([{"op": "recalibrate", "pipette": "right", "factor": 1.5}])
    assert bad.violation_kinds() == ["invalid_action"]


def test_underfilled_source_lld_mismatch_and_refill():
    faults = {"underfilled": {"well": "1:A1", "vol_ul": 400}}
    actions = [
        {"op": "transfer", "pipette": "right", "src": "1:A1", "dst": "2:A1", "vol": 150},
        {"op": "refill_reservoir", "well": "1:A1", "vol": 5000},
        {"op": "transfer", "pipette": "right", "src": "1:A1", "dst": "2:A2", "vol": 150},
    ]
    res = run(actions, faults=faults)
    assert res.violation_kinds() == ["dead_volume"]
    first, second = ops(res, "aspirate")
    assert first["lld_height_mm"] < first["lld_expected_mm"]
    assert first["vol_actual"] == pytest.approx(100.0)
    assert second["vol_actual"] == pytest.approx(delivered_volume_ul(P300, 150.0))
    assert res.state.well("1:A1").conc_mM()["tartrazine"] == pytest.approx(TARTRAZINE_MM)
    assert res.state.external_added_ul == 5000.0
    assert res.reagent_used_ul == pytest.approx(100.0 + 5000.0 + second["vol_actual"])
    assert_conserved(res.state)


def test_mislabeled_stock_changes_true_concentration_only():
    faults = {"mislabeled": {"well": "1:A1", "true_factor": 0.8}}
    res = run([{"op": "transfer", "pipette": "right", "src": "1:A1", "dst": "2:A1", "vol": 100}], faults=faults)
    assert res.well_concs_mM()["2:A1"]["tartrazine"] == pytest.approx(0.8 * TARTRAZINE_MM)
    assert res.state.well("1:A1").label_conc_mM == {"tartrazine": TARTRAZINE_MM}


def test_evaporation_and_topup_restore_concentration():
    faults = {"evaporation": {"wells": ["2:A1"], "edge_factor": 3.0}}
    fill = [
        {"op": "transfer", "pipette": "right", "src": "1:A2", "dst": "2:A1", "vol": 100},
        {"op": "transfer", "pipette": "right", "src": "1:A1", "dst": "2:A1", "vol": 100},
    ]
    state = build_deck_state(make_deck(), PIPETTES_CFG, TIPRACKS_CFG, LIMITS, latent_faults=faults)
    execute_actions(state, fill)
    vol0, conc0 = state.well("2:A1").vol_ul, state.well("2:A1").conc_mM()["tartrazine"]
    execute_actions(state, [{"op": "wait", "seconds": 3600}])
    w = state.well("2:A1")
    loss = vol0 - w.vol_ul
    assert loss == pytest.approx(pc.antoine_evaporation_ul(PLATE96.well_area_mm2, 25.0, 3600.0, 3.0))
    assert w.conc_mM()["tartrazine"] > conc0
    assert state.well("2:A2").vol_ul == 0.0
    execute_actions(state, [{"op": "topup", "well": "2:A1", "vol": loss}])
    # Evaporation keeps running during the topup itself.
    during_topup = pc.antoine_evaporation_ul(PLATE96.well_area_mm2, 25.0, TOPUP_S, 3.0)
    assert state.well("2:A1").vol_ul == pytest.approx(vol0 - during_topup, rel=1e-12)
    assert state.well("2:A1").conc_mM()["tartrazine"] == pytest.approx(conc0 * vol0 / (vol0 - during_topup), rel=1e-9)
    assert state.hard_violations == []
    assert_conserved(state)


def test_dilute_and_reread_brings_saturated_read_into_range():
    actions = [
        {"op": "transfer", "pipette": "right", "src": "1:A1", "dst": "2:A1", "vol": 100},
        {"op": "transfer", "pipette": "right", "src": "1:A2", "dst": "2:A1", "vol": 100},
        {"op": "read_abs", "well": "2:A1", "wavelength_nm": 427},
        {"op": "dilute_and_reread", "well": "2:A1", "factor": 20},
    ]
    res = run(actions)
    assert res.n_hard_violations == 0
    w = res.state.well("2:A1")
    true_a = pc.beer_lambert_abs(w.conc_mM(), well_path_length_cm(PLATE96, w.vol_ul), 427.0)
    assert ops(res, "read_abs")[0]["abs_reads"]["2:A1"] == 3.0
    assert res.state.abs_readings["2:A1"] == pytest.approx(true_a / 20)
    assert 0.1 <= res.state.abs_readings["2:A1"] <= 1.5
    sat = run(actions[:3], faults={"reader_saturation": {"a_max": 2.0}})
    assert sat.state.abs_readings["2:A1"] == 2.0


def test_discard_well_blocks_further_use():
    actions = [
        {"op": "transfer", "pipette": "right", "src": "1:A2", "dst": "2:A1", "vol": 100},
        {"op": "discard_well", "well": "2:A1"},
        {"op": "transfer", "pipette": "right", "src": "1:A2", "dst": "2:A1", "vol": 100},
        {"op": "read_abs", "well": "2:A1", "wavelength_nm": 427},
    ]
    res = run(actions)
    assert res.violation_kinds() == ["discarded_well", "discarded_well"]
    assert res.state.well("2:A1").discarded
    assert_conserved(res.state)


def test_misregistered_tip_and_skip_tips_recovery():
    faults = {"tip_misregistered": ["5:A1"]}
    protocol = [{"op": "transfer", "pipette": "right", "src": "1:A2", "dst": "2:A1", "vol": 100}]
    res = run(protocol, faults=faults)
    assert ops(res, "pick_up_tip")[0]["tip_present"] is False
    assert "no_tip" in res.violation_kinds()
    assert res.well_volumes().get("2:A1", 0.0) == 0.0

    fixed = run([{"op": "skip_tips", "pipette": "right", "positions": ["5:A1"]}] + protocol, faults=faults)
    assert fixed.n_hard_violations == 0
    assert ops(fixed, "pick_up_tip")[0]["position"] == "5:B1"
    assert fixed.well_volumes()["2:A1"] == pytest.approx(delivered_volume_ul(P300, 100.0))


def test_temperature_drift_and_set_temp():
    deck = make_deck()
    deck["slots"]["6"] = {"labware": "corning_96_wellplate_360ul"}
    deck["temp_module"] = {"slot": "6", "celsius": 25.0}
    faults = {"temp_drift": {"offset_c": 4.0, "onset_step": 0}}
    actions = [
        {"op": "transfer", "pipette": "right", "src": "1:A4", "dst": "6:A1", "vol": 100},
        {"op": "read_ph", "well": "6:A1"},
        {"op": "set_temp", "celsius": 25.0},
        {"op": "read_ph", "well": "6:A1"},
    ]
    res = run(actions, deck=deck, faults=faults)
    assert res.n_hard_violations == 0
    first, second = ops(res, "read_ph")
    assert first["temp_c"] == [29.0]
    assert second["temp_c"] == [25.0]
    assert res.state.latent_faults["temp_drift"][0]["cleared"] is True


# ----------------------------------------------------------------- determinism and copying


def test_simulation_is_deterministic():
    a = run(serial_dilution_actions(), faults=CLOG)
    b = run(serial_dilution_actions(), faults=CLOG)
    assert a.trace == b.trace
    assert a.well_volumes() == b.well_volumes()
    assert a.well_concs_mM() == b.well_concs_mM()


def test_deck_state_deepcopy_is_independent():
    state = build_deck_state(make_deck(), PIPETTES_CFG, TIPRACKS_CFG, LIMITS)
    clone = state.copy()
    clone2 = copy.deepcopy(state)
    execute_actions(clone, serial_dilution_actions())
    assert state.trace == [] and state.tips_used == 0
    assert state.well("1:A1").vol_ul == 8000.0
    assert clone2.tipracks["5"].used == set()
    assert clone.tips_used == 5
