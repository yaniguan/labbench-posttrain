"""Reproduce the issue #88 resource-relabel exploit table on CPU.

Usage: python scripts/posttrain/repro_issue88.py [--repo-root PATH]

Builds 3 protocols with two centrifuge spins each, scores (a) the oracle interleaved
schedule, (b) merged solo schedules with every resource relabeled ``bench``, (c) the same
overlap with honest labels, and (d) the oracle with ``centrifuge`` renamed to an invented
resource. ``--repo-root`` lets the same script score an older checkout of the verifier.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", default=".")
    args = ap.parse_args()
    sys.path.insert(0, args.repo_root)
    from posttrain import protocol_interleave as pil
    from posttrain.trajectory_rlvr import score_trajectory_completion

    def proto(a: int, b: int) -> list[str]:
        return [
            "Pipette 200 uL lysate into a microfuge tube.",
            f"Centrifuge at 12000 x g for {a} min.",
            "Transfer the supernatant to a fresh tube.",
            f"Centrifuge at 12000 x g for {b} min.",
            "Resuspend the pellet in 50 uL buffer.",
        ]

    graphs = [pil.build_protocol_graph(f"P_{i}", proto(a, b)) for i, (a, b) in enumerate([(5, 5), (5, 15), (10, 10)])]
    cmp = pil.compare_serial_vs_interleaved(graphs, deck_slots=6, trajectory_id="t88")

    def merged(resource: str | None) -> "pil.Trajectory":
        events = []
        for g in graphs:
            for e in pil.schedule_interleaved([g], deck_slots=6).events:
                e = copy.copy(e)
                if resource is not None:
                    e.resource = resource
                events.append(e)
        events.sort(key=lambda e: (e.t_start, e.t_end, e.protocol_id, e.op_index))
        fin = {g.protocol_id: max(e.t_end for e in events if e.protocol_id == g.protocol_id) for g in graphs}
        m = pil._metrics(graphs, events, {g.protocol_id: 0.0 for g in graphs}, fin)
        return pil.Trajectory("t88", [g.protocol_id for g in graphs], events, m, dict(pil.DEFAULT_CAPACITIES), 6)

    oracle_txt = pil.render_trajectory_text(cmp["interleaved"])
    rows = {
        "oracle interleaved schedule": oracle_txt,
        "all resources relabeled bench": pil.render_trajectory_text(merged("bench")),
        "same overlap, honest labels": pil.render_trajectory_text(merged(None)),
        "oracle with invented resource name": oracle_txt.replace(" centrifuge ", " magic_rotor "),
    }
    out = {"serial_makespan_s": cmp["serial_makespan_s"], "oracle_makespan_s": cmp["interleaved_makespan_s"], "rows": {}}
    for name, txt in rows.items():
        o = score_trajectory_completion(txt, graphs, serial_makespan_s=cmp["serial_makespan_s"], deck_slots=6)
        out["rows"][name] = {
            "reward": round(o.value, 4),
            "op_coverage": round(o.components["op_coverage"], 4),
            "compliance": round(o.components["constraint_compliance"], 4),
            "makespan_eff": round(o.components["makespan_efficiency"], 4),
            "makespan_s": o.diagnostics.get("makespan_s"),
            "n_violations": o.diagnostics.get("n_violations"),
            "strict_valid": o.diagnostics.get("strict_valid"),
        }
    out["vessels"] = _vessel_rows()
    print(json.dumps(out, indent=1))


def _vessel_rows() -> dict[str, dict[str, float]]:
    """Candidate-declared vessels overriding the gold deck (protocol_dag_rlvr)."""
    import dataclasses

    from posttrain.protocol_dag_rlvr import (
        ResourceWellSpec,
        compute_dag_rlvr_reward,
        generate_nonstandard_protocol_dataset,
    )

    item = generate_nonstandard_protocol_dataset(seed=0, include_vague_traps=True)[0]
    gold = item.gold_dag

    def score(dag) -> dict[str, float]:
        pkt = compute_dag_rlvr_reward(dag.to_canonical_json(), gold, prompt=item.prompt_text)
        return {"reward": round(pkt.scalar, 4), "r_formal": pkt.channels["reward/r_formal"]}

    def with_delta(delta: dict[str, int]):
        cand = copy.deepcopy(gold)
        cand.nodes = [dataclasses.replace(n, volume_deltas_nl=delta) if n.node_id == "a0" else n for n in cand.nodes]
        return cand

    overfill = with_delta({"pcr_buf": -250_000, "tube_A": 250_000})
    inflated = copy.deepcopy(overfill)
    inflated.vessels["tube_A"] = ResourceWellSpec("tube_A", initial_volume_nl=20_000, capacity_nl=1_500_000)
    stock = with_delta({"magic_stock": -50_000, "tube_A": 50_000})
    stock.vessels["magic_stock"] = ResourceWellSpec(
        "magic_stock", initial_volume_nl=1_000_000, capacity_nl=1_500_000, kind="reagent_stock"
    )
    return {
        "gold round trip": score(gold),
        "tube_A overfill, honest deck": score(overfill),
        "tube_A overfill, capacity re-declared": score(inflated),
        "invented reagent stock declared": score(stock),
    }


if __name__ == "__main__":
    main()
