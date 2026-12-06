"""Regressions: deck slots must never be booked before their release, and the flat
``cu_seqlens`` from ``collate_varlen`` must tile the padded batch when rows differ in width."""
from __future__ import annotations

import random

import pytest

from posttrain import protocol_interleave as pil
from posttrain import varlen_packing as vp

STEPS = ["Wash 3 times with 300 µL PBST.", "Add 200 µL blocking buffer and incubate 1 h at RT.",
         "Add 100 µL sample and incubate 2 h at 37 °C.",
         "Add 100 µL TMB substrate and incubate 15 min at RT in the dark.",
         "Add 50 µL stop solution (2 N H2SO4).", "Read absorbance at 450 nm.",
         "Add 1 mL trypsin and incubate at 37 °C for 5 min.", "Add 4 mL medium to neutralize.",
         "Centrifuge at 300 ×g for 5 min.", "Resuspend pellet in 1 mL medium.", "Thaw reagents on ice.",
         "Seal the plate and spin down briefly.", "Heat shock at 42 °C for 45 s.",
         "Incubate overnight at 4 °C.", "Run PCR: 95 °C 30 s, 55 °C 30 s, 72 °C 60 s for 30 cycles.",
         "Shake for 10 min.", "Fix cells with 4% PFA for 10 min.", "Image under microscope."]


def _graph(pid, hold_s, slots, deps=()):
    return pil.ProtocolGraph(pid, [pil.Op(pid, 0, 0, "active", "arm", 10.0, "x"),
                                   pil.Op(pid, 1, 0, "hold", "bench", hold_s, "wait")], slots, depends_on=deps)


def _span(traj, pid):
    evs = [e for e in traj.events if e.protocol_id == pid]
    return min(e.t_start for e in evs), max(e.t_end for e in evs)


def test_admission_never_backdated_before_consumed_release():
    # A holds the whole deck until 1010; B depends on A. C must not slip into t=0 just
    # because the slots A frees were already counted as free when B was admitted.
    gs = [_graph("A", 1000.0, 3), _graph("B", 500.0, 2, ("A",)), _graph("C", 10.0, 1)]
    traj = pil.schedule_interleaved(gs, deck_slots=3)
    assert pil.check_trajectory(traj, gs) == []
    a_end = _span(traj, "A")[1]
    assert a_end == pytest.approx(1010.0)
    assert _span(traj, "B")[0] >= a_end
    assert _span(traj, "C")[0] >= 1010.0


@pytest.mark.parametrize("seed", range(60))  # seeds 9, 24 and 44 overlapped deck use before the fix
@pytest.mark.parametrize("interleave", [True, False])
def test_seeded_fuzz_trajectories_pass_checker(seed, interleave):
    r = random.Random(seed)
    gs = []
    for i in range(r.randint(2, 5)):
        deps = [f"p{j}" for j in range(i) if r.random() < 0.2]
        gs.append(pil.build_protocol_graph(f"p{i}", r.sample(STEPS, r.randint(2, 7)),
                                           deck_slots=r.randint(1, 3), depends_on=deps))
    traj = pil.schedule_interleaved(gs, deck_slots=r.randint(3, 6), interleave=interleave)
    assert pil.check_trajectory(traj, gs) == []


def _ragged_packs():
    docs = [{"doc_key": k, "input_ids": [i + 1] * n} for i, (k, n) in enumerate([("a", 4), ("b", 3), ("c", 3)])]
    return vp.pack_documents(docs, max_seq_len=6, pad_to_max=False)


def test_collate_varlen_flat_cu_seqlens_counts_row_padding():
    pytest.importorskip("torch")
    packs = _ragged_packs()
    assert [len(p.input_ids) for p in packs] == [4, 6]
    b = vp.collate_varlen(packs)
    flat = b["input_ids"].flatten().tolist()
    cu = b["cu_seqlens_flat"].tolist()
    assert flat == [1, 1, 1, 1, 0, 0, 2, 2, 2, 3, 3, 3]
    assert cu == [0, 4, 6, 9, 12]
    assert cu[-1] == len(flat)
    # every segment holds a single document (or only padding)
    for a, z in zip(cu, cu[1:]):
        assert len(set(flat[a:z])) == 1
    assert b["max_seqlen"] == 4


def test_flat_cu_seqlens_row_width():
    packs = _ragged_packs()
    assert vp.flat_cu_seqlens(packs) == ([0, 4, 7, 10], 4)
    assert vp.flat_cu_seqlens(packs, row_width=6) == ([0, 4, 6, 9, 12], 4)
    assert vp.flat_cu_seqlens(packs, row_width=6, include_padding=False) == ([0, 4, 7, 10], 4)
    with pytest.raises(ValueError):
        vp.flat_cu_seqlens(packs, row_width=5)
