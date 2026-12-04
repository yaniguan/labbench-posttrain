"""Multi-protocol DAG interleaving with time padding, deck limits and trajectory export."""
from __future__ import annotations

import copy
import json

import pytest

from posttrain import protocol_interleave as pil

ELISA = ["Wash 3 times with 300 \u00b5L PBST.", "Add 200 \u00b5L blocking buffer and incubate 1 h at RT.",
         "Add 100 \u00b5L sample and incubate 2 h at 37 \u00b0C.", "Wash 3 times.",
         "Add 100 \u00b5L TMB substrate and incubate 15 min at RT in the dark.",
         "Add 50 \u00b5L stop solution (2 N H2SO4).", "Read absorbance at 450 nm."]
PASSAGE = ["Remove medium and wash cells with 2 mL PBS.", "Add 1 mL trypsin and incubate at 37 \u00b0C for 5 min.",
           "Add 4 mL medium to neutralize.", "Centrifuge at 300 \u00d7g for 5 min.", "Resuspend pellet in 1 mL medium."]
PCR = ["Thaw reagents on ice.", "Prepare master mix with 10 \u00b5L 2x buffer and 1 \u00b5L primer.",
       "Add 2 \u00b5L template to each well.", "Seal the plate and spin down briefly.",
       "Run PCR: 95 \u00b0C 30 s, 55 \u00b0C 30 s, 72 \u00b0C 60 s for 30 cycles."]


def graphs():
    return [pil.build_protocol_graph("elisa", ELISA), pil.build_protocol_graph("passage", PASSAGE),
            pil.build_protocol_graph("pcr", PCR), pil.build_protocol_graph("passage_b", PASSAGE)]


def test_graph_construction_padding_and_instruments():
    g = pil.build_protocol_graph("passage", PASSAGE)
    tight = [o for o in g.ops if o.kind == "hold" and o.pad_class == "tight_window"]
    assert len(tight) == 1 and tight[0].resource == "incubator" and tight[0].reserve_arm_before_end_s == 60.0
    spin = [o for o in g.ops if o.resource == "centrifuge"][0]
    assert spin.ramp_pad_s == pil.RAMP_PADDING_SECONDS["centrifuge"] and spin.duration_s == 300 + 120
    pcr = pil.build_protocol_graph("pcr", PCR)
    tc = [o for o in pcr.ops if o.resource == "thermocycler"][0]
    assert tc.duration_s == pytest.approx(120 * 30 + 300)
    assert any(o.pad_class == "equilibration" and o.resource == "bench" for o in pcr.ops)
    # the neutralization after trypsin must follow the unload with zero slack
    after = [o for o in g.ops if o.kind == "active" and "neutralize" in o.text][0]
    assert after.max_wait_s == 0.0


def test_interleaving_is_valid_and_faster_than_serial():
    gs = graphs()
    cmp = pil.compare_serial_vs_interleaved(gs, deck_slots=8)
    assert pil.check_trajectory(cmp["interleaved"], gs) == []
    assert pil.check_trajectory(cmp["serial"], gs) == []
    assert cmp["speedup"] > 1.5
    assert cmp["arm_utilization_interleaved"] > cmp["arm_utilization_serial"]
    traj = cmp["interleaved"]
    pads = [e for e in traj.events if e.kind == "padding"]
    assert pads and all(e.resource == "arm" for e in pads)
    for p in pads:  # reservation ends exactly when the tight hold ends
        hold = [e for e in traj.events if e.kind == "hold" and e.protocol_id == p.protocol_id and e.op_index == p.op_index][0]
        assert p.t_end == hold.t_end and p.t_end - p.t_start <= 60.0


def test_serial_mode_never_overlaps_protocols():
    gs = graphs()
    traj = pil.schedule_interleaved(gs, interleave=False)
    spans = sorted((min(e.t_start for e in traj.events if e.protocol_id == p), max(e.t_end for e in traj.events if e.protocol_id == p))
                   for p in traj.protocol_ids)
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))


def test_deck_limit_and_cross_protocol_dependencies():
    gs = graphs()
    gs.append(pil.build_protocol_graph("pcr_after_passage", PCR, depends_on=["passage"]))
    traj = pil.schedule_interleaved(gs, deck_slots=4)
    assert pil.check_trajectory(traj, gs) == []
    first = min(e.t_start for e in traj.events if e.protocol_id == "pcr_after_passage")
    assert first >= traj.metrics["per_protocol"]["passage"]["end_s"]
    with pytest.raises(ValueError):
        pil.schedule_interleaved([pil.build_protocol_graph("x", PCR, depends_on=["missing"])])
    with pytest.raises(ValueError):
        pil.schedule_interleaved([pil.build_protocol_graph("x", PCR, deck_slots=9)], deck_slots=4)


def test_checker_catches_tampering():
    gs = graphs()
    traj = pil.schedule_interleaved(gs)
    bad = copy.deepcopy(traj)
    unload = [e for e in bad.events if e.kind == "unload" and e.pad_class == "tight_window"][0]
    unload.t_start += 30
    unload.t_end += 30
    errs = pil.check_trajectory(bad, gs)
    assert any("tight window violated" in e for e in errs)
    bad2 = copy.deepcopy(traj)
    arms = [e for e in bad2.events if e.resource == "arm" and e.kind == "active"]
    arms[1].t_start, arms[1].t_end = arms[0].t_start, arms[0].t_start + (arms[1].t_end - arms[1].t_start)
    assert any("capacity exceeded on arm" in e for e in pil.check_trajectory(bad2, gs))


def test_trajectory_export_schema_and_text():
    traj = pil.schedule_interleaved(graphs(), trajectory_id="t0")
    d = json.loads(json.dumps(traj.to_dict()))
    assert d["schema"] == pil.TRAJECTORY_SCHEMA and d["trajectory_id"] == "t0"
    assert d["capacities"]["deck"] is None  # infinite capacity serialized as null
    assert d["text"].startswith("<trajectory id=t0") and d["text"].endswith("</trajectory>")
    assert "pad=tight_window" in d["text"] and "PADDING arm" in d["text"]
    times = [e["t_start"] for e in d["events"]]
    assert times == sorted(times)


def test_structured_step_dicts_are_supported():
    g = pil.build_protocol_graph("ts", [{"type": "transfer", "source": "reservoir:A1", "dest": "plate1:A1", "volume": 50},
                                        {"type": "incubate", "temperature": 37, "time": 30, "time_unit": "min"}])
    hold = [o for o in g.ops if o.kind == "hold"][0]
    assert hold.resource == "incubator" and hold.duration_s == 1800


def test_check_trajectory_handles_missing_protocol_without_value_error():
    gs = graphs()
    traj = pil.schedule_interleaved(gs)
    dropped_pid = gs[-1].protocol_id
    partial = copy.deepcopy(traj)
    partial.events = [e for e in partial.events if e.protocol_id != dropped_pid]
    errs = pil.check_trajectory(partial, gs)
    assert any(f"missing op {dropped_pid}#" in e for e in errs)
