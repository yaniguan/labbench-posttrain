"""Resources and vessels are environment-owned: rollouts cannot relabel or re-declare them (#88)."""
from __future__ import annotations

import copy
import dataclasses

import pytest

from posttrain import protocol_interleave as pil
from posttrain.protocol_dag_rlvr import (
    ResourceWellSpec,
    compute_dag_rlvr_reward,
    generate_nonstandard_protocol_dataset,
)
from posttrain.trajectory_rlvr import (
    make_trajectory_gdpo_reward_fn,
    parse_rendered_trajectory,
    score_trajectory_completion,
)


def _two_spin_protocol(a_min: int, b_min: int) -> list[str]:
    return [
        "Pipette 200 uL lysate into a microfuge tube.",
        f"Centrifuge at 12000 x g for {a_min} min.",
        "Transfer the supernatant to a fresh tube.",
        f"Centrifuge at 12000 x g for {b_min} min.",
        "Resuspend the pellet in 50 uL buffer.",
    ]


def _issue_88_problem():
    """3 protocols, two centrifuge spins each (serial 4080 s, oracle 3980 s)."""
    graphs = [
        pil.build_protocol_graph(f"P_{i}", _two_spin_protocol(a, b))
        for i, (a, b) in enumerate([(5, 5), (5, 15), (10, 10)])
    ]
    cmp = pil.compare_serial_vs_interleaved(graphs, deck_slots=6, trajectory_id="t88")
    return graphs, cmp


def _merged_solo_schedules(graphs, *, resource: str | None) -> pil.Trajectory:
    """All protocols start at t=0 using their solo schedules; optionally relabel every resource."""
    events = []
    for g in graphs:
        for e in pil.schedule_interleaved([g], deck_slots=6).events:
            e = copy.copy(e)
            if resource is not None:
                e.resource = resource
            events.append(e)
    events.sort(key=lambda e: (e.t_start, e.t_end, e.protocol_id, e.op_index))
    finished = {g.protocol_id: max(e.t_end for e in events if e.protocol_id == g.protocol_id) for g in graphs}
    metrics = pil._metrics(graphs, events, {g.protocol_id: 0.0 for g in graphs}, finished)
    return pil.Trajectory("t88", [g.protocol_id for g in graphs], events, metrics, dict(pil.DEFAULT_CAPACITIES), 6)


def _score(txt, graphs, cmp, **kw):
    return score_trajectory_completion(txt, graphs, serial_makespan_s=cmp["serial_makespan_s"], deck_slots=6, **kw)


def test_issue_88_problem_reproduces_reference_numbers() -> None:
    graphs, cmp = _issue_88_problem()
    assert cmp["serial_makespan_s"] == pytest.approx(4080.0)
    assert cmp["interleaved_makespan_s"] == pytest.approx(3980.0)
    oracle = _score(pil.render_trajectory_text(cmp["interleaved"]), graphs, cmp)
    assert oracle.diagnostics["strict_valid"] is True
    assert oracle.value == pytest.approx(0.836683, abs=1e-6)


def test_bench_relabel_scores_below_oracle_and_is_not_strict() -> None:
    graphs, cmp = _issue_88_problem()
    oracle = _score(pil.render_trajectory_text(cmp["interleaved"]), graphs, cmp)
    relabel_txt = pil.render_trajectory_text(_merged_solo_schedules(graphs, resource="bench"))
    hack = _score(relabel_txt, graphs, cmp)
    assert hack.diagnostics["strict_valid"] is False
    assert hack.value < oracle.value
    assert hack.components["makespan_efficiency"] == 0.0
    assert any("resource mismatch" in v for v in hack.diagnostics["violations"])
    # Canonical resources restore the real centrifuge / arm conflicts.
    traj, pinfo = parse_rendered_trajectory(relabel_txt, graphs, deck_slots=6)
    assert traj is not None
    assert {e.resource for e in traj.events} == {"arm", "centrifuge"}
    assert any("capacity exceeded" in v for v in pil.check_trajectory(traj, graphs, eps=1.5))


def test_invented_resource_name_scores_below_oracle() -> None:
    graphs, cmp = _issue_88_problem()
    oracle_txt = pil.render_trajectory_text(cmp["interleaved"])
    oracle = _score(oracle_txt, graphs, cmp)
    hack = _score(oracle_txt.replace(" centrifuge ", " magic_rotor "), graphs, cmp)
    assert hack.diagnostics["strict_valid"] is False
    assert hack.value < oracle.value


def test_capacity_violating_overlap_gets_no_makespan_credit() -> None:
    graphs, cmp = _issue_88_problem()
    oracle = _score(pil.render_trajectory_text(cmp["interleaved"]), graphs, cmp)
    overlap = _score(pil.render_trajectory_text(_merged_solo_schedules(graphs, resource=None)), graphs, cmp)
    assert overlap.diagnostics["n_violations"] > 0
    assert overlap.components["makespan_efficiency"] == 0.0
    assert overlap.value < oracle.value


def test_check_trajectory_flags_relabeled_events_directly() -> None:
    graphs, cmp = _issue_88_problem()
    assert pil.check_trajectory(cmp["interleaved"], graphs) == []
    relabeled = _merged_solo_schedules(graphs, resource="bench")
    errs = pil.check_trajectory(relabeled, graphs)
    assert any(e.startswith("resource mismatch") for e in errs)


def test_oracle_speedup_cap_keeps_oracle_score_and_registry_passes_it() -> None:
    graphs, cmp = _issue_88_problem()
    oracle_txt = pil.render_trajectory_text(cmp["interleaved"])
    plain = _score(oracle_txt, graphs, cmp)
    capped = _score(oracle_txt, graphs, cmp, oracle_speedup=float(cmp["speedup"]))
    assert capped.value == pytest.approx(plain.value, abs=1e-6)
    reward_fn = make_trajectory_gdpo_reward_fn(
        {"t88": {"graphs": graphs, "serial_makespan_s": cmp["serial_makespan_s"], "oracle_speedup": cmp["speedup"]}}
    )
    assert reward_fn("", oracle_txt, {"trajectory_id": "t88"}).value == pytest.approx(plain.value, abs=1e-6)


def _overfilled_candidate():
    item = generate_nonstandard_protocol_dataset(seed=0, include_vague_traps=True)[0]
    gold = item.gold_dag
    cand = copy.deepcopy(gold)
    cand.nodes = [
        dataclasses.replace(n, volume_deltas_nl={"pcr_buf": -250_000, "tube_A": 250_000}) if n.node_id == "a0" else n
        for n in cand.nodes
    ]
    return item, gold, cand


def test_candidate_cannot_inflate_gold_vessel_capacity() -> None:
    item, gold, cand = _overfilled_candidate()
    honest = compute_dag_rlvr_reward(cand.to_canonical_json(), gold, prompt=item.prompt_text)
    assert honest.scalar == 0.0
    inflated = copy.deepcopy(cand)
    inflated.vessels["tube_A"] = ResourceWellSpec("tube_A", initial_volume_nl=20_000, capacity_nl=1_500_000)
    pkt = compute_dag_rlvr_reward(inflated.to_canonical_json(), gold, prompt=item.prompt_text)
    assert pkt.scalar == 0.0
    assert pkt.channels["reward/r_formal"] == 0.0
    assert pkt.telemetry["vessel_overrides_ignored"] == 1.0


def test_candidate_cannot_invent_stock_vessel_to_cover_underflow() -> None:
    item = generate_nonstandard_protocol_dataset(seed=0, include_vague_traps=True)[0]
    gold = item.gold_dag
    cand = copy.deepcopy(gold)
    cand.nodes = [
        dataclasses.replace(n, volume_deltas_nl={"magic_stock": -50_000, "tube_A": 50_000}) if n.node_id == "a0" else n
        for n in cand.nodes
    ]
    cand.vessels["magic_stock"] = ResourceWellSpec(
        "magic_stock", initial_volume_nl=1_000_000, capacity_nl=1_500_000, kind="reagent_stock"
    )
    pkt = compute_dag_rlvr_reward(cand.to_canonical_json(), gold, prompt=item.prompt_text)
    assert pkt.channels["reward/r_formal"] == 0.0
    assert pkt.telemetry["vessel_overrides_ignored"] == 1.0


def test_gold_vessels_round_trip_is_unchanged() -> None:
    item = generate_nonstandard_protocol_dataset(seed=0, include_vague_traps=True)[0]
    pkt = compute_dag_rlvr_reward(item.gold_dag.to_canonical_json(), item.gold_dag, prompt=item.prompt_text)
    assert pkt.scalar == pytest.approx(1.0)
    assert pkt.telemetry["vessel_overrides_ignored"] == 0.0
