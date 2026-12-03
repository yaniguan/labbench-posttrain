"""Protocol training-corpus builder: density filter -> clean/enrich -> interleave -> pack.

Pipeline (each stage is independently testable):

1. ``analyze``   per-protocol physical density (``protocol_density.analyze_protocol``),
                 serial duty cycle and time-padding profile; low-signal protocols are
                 dropped with an explicit reason.
2. ``clean``     boilerplate stripped (quantities provably preserved) and implicit robot
                 primitives made explicit (``[implicit] ...`` lines).
3. ``interleave``protocols are grouped ``group_size`` at a time into resource-constrained
                 DAGs with deck-slot limits and explicit time padding, scheduled, verified
                 by ``check_trajectory`` and rendered as concurrent execution trajectories.
4. ``pack``      cleaned protocols and trajectories are tokenized and packed into rows
                 with ``cu_seqlens`` / per-document ``position_ids`` (``varlen_packing``).
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from . import protocol_density as pdens
from . import protocol_interleave as pil
from . import varlen_packing as vp

Encoder = Callable[[str], list[int]]
_PIECE_RE = re.compile(r"\s?[A-Za-z]{1,8}|\s?\d{1,3}|\s?[^\sA-Za-z\d]")


def hashing_encoder(vocab_size: int = 32000, offset: int = 3) -> Encoder:
    """Deterministic tokenizer-free encoder for tests and dry runs (not for real training)."""

    def enc(text: str) -> list[int]:
        return [offset + int(hashlib.blake2s(p.encode(), digest_size=4).hexdigest(), 16) % (vocab_size - offset)
                for p in _PIECE_RE.findall(text)]

    return enc


def hf_encoder(name: str) -> tuple[Encoder, int]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    eos = tok.eos_token_id

    def enc(text: str) -> list[int]:
        ids = tok(text, add_special_tokens=False)["input_ids"]
        return ids + ([eos] if eos is not None else [])

    return enc, int(pad)


def record_steps(rec: Mapping[str, Any]) -> list[str]:
    for key in ("steps", "protocol_steps"):
        if rec.get(key):
            return [s if isinstance(s, str) else json.dumps(s) for s in rec[key]]
    text = str(rec.get("text") or rec.get("protocol") or "")
    return [ln for ln in text.split("\n") if ln.strip()]


def record_id(rec: Mapping[str, Any], idx: int) -> str:
    return str(rec.get("protocol_id") or rec.get("id") or f"protocol_{idx:05d}")


def analyze_records(records: Sequence[Mapping[str, Any]], *, min_density_score: float = 40.0,
                    drop_flags: Sequence[str] = ("filler_heavy",), min_steps: int = 2,
                    token_counter: pdens.TokenCounter | None = None) -> tuple[list[dict[str, Any]], dict[str, int]]:
    kept: list[dict[str, Any]] = []
    dropped: dict[str, int] = {}
    for i, rec in enumerate(records):
        steps = record_steps(rec)
        if len(steps) < min_steps:
            dropped["too_few_steps"] = dropped.get("too_few_steps", 0) + 1
            continue
        rep = pdens.analyze_protocol(steps, token_counter=token_counter)
        bad = [f for f in rep.flags if f in drop_flags]
        if bad:
            dropped[bad[0]] = dropped.get(bad[0], 0) + 1
            continue
        if rep.density_score < min_density_score:
            dropped["low_density_score"] = dropped.get("low_density_score", 0) + 1
            continue
        cleaned = pdens.clean_protocol(steps, token_counter=token_counter)
        enriched = pdens.enrich_implicit_actions(cleaned.steps)
        kept.append({
            "protocol_id": record_id(rec, i), "steps": steps, "clean_steps": cleaned.steps,
            "enriched_steps": enriched.steps, "density": rep.to_dict(),
            "duty_cycle": pdens.estimate_duty_cycle(steps).to_dict(),
            "time_padding": pdens.classify_time_padding(steps).to_dict(),
            "cleaning": {"token_reduction": round(cleaned.token_reduction, 4), "dropped_segments": cleaned.dropped_segments,
                         "implicit_added": enriched.n_implicit_added, "missing_parameters": enriched.missing_parameters},
        })
    return kept, dropped


def render_protocol_doc(p: Mapping[str, Any]) -> str:
    d = p["density"]
    tp = p["time_padding"]
    head = (f"<protocol id={p['protocol_id']} actions_per_1k={d['actions_per_1k']} quantities_per_1k={d['quantities_per_1k']} "
            f"transitions_per_1k={d['transitions_per_1k']} padding={tp['tier']}>")
    return "\n".join([head, *p["enriched_steps"], "</protocol>"])


GROUPINGS = ("duration_balanced", "random")


def build_trajectories(kept: Sequence[Mapping[str, Any]], *, group_size: int = 3, deck_slots: int = 6,
                       max_trajectories: int | None = None, seed: int = 0, grouping: str = "duration_balanced",
                       **graph_kw: Any) -> list[dict[str, Any]]:
    """Group protocols and schedule each group as one interleaved trajectory.

    ``duration_balanced`` groups protocols with similar serial wall-clock time, so one
    overnight protocol does not dominate a group of 1-hour protocols (interleaving speed-up
    is bounded by ``sum(spans) / max(span)``); ``random`` mixes durations uniformly.
    """
    if grouping not in GROUPINGS:
        raise ValueError(f"grouping must be one of {GROUPINGS}")
    rng = random.Random(seed)
    idx = list(range(len(kept)))
    rng.shuffle(idx)
    if grouping == "duration_balanced":
        idx.sort(key=lambda i: kept[i]["duty_cycle"]["wall_seconds"])
        groups = [idx[g:g + group_size] for g in range(0, len(idx) - group_size + 1, group_size)]
        rng.shuffle(groups)
        idx = [i for grp in groups for i in grp]
    out: list[dict[str, Any]] = []
    for g0 in range(0, len(idx) - group_size + 1, group_size):
        if max_trajectories is not None and len(out) >= max_trajectories:
            break
        group = [kept[i] for i in idx[g0:g0 + group_size]]
        try:
            graphs = [pil.build_protocol_graph(p["protocol_id"], p["clean_steps"], **graph_kw) for p in group]
            cmp = pil.compare_serial_vs_interleaved(graphs, deck_slots=deck_slots, trajectory_id=f"traj_{len(out):05d}")
        except (ValueError, RuntimeError):
            continue
        traj = cmp["interleaved"]
        violations = pil.check_trajectory(traj, graphs)
        if violations:
            raise AssertionError(f"scheduler produced an invalid trajectory: {violations[:3]}")
        d = traj.to_dict()
        d["metrics"].update({"serial_makespan_s": cmp["serial_makespan_s"], "speedup_vs_serial": cmp["speedup"],
                             "arm_utilization_serial": cmp["arm_utilization_serial"]})
        out.append(d)
    return out


def build_training_corpus(records: Sequence[Mapping[str, Any]], *, encoder: Encoder, pad_token_id: int = 0,
                          max_seq_len: int = 4096, group_size: int = 3, deck_slots: int = 6,
                          max_trajectories: int | None = None, min_density_score: float = 40.0,
                          drop_flags: Sequence[str] = ("filler_heavy",), seed: int = 0,
                          include_single_protocols: bool = True, grouping: str = "duration_balanced") -> dict[str, Any]:
    kept, dropped = analyze_records(records, min_density_score=min_density_score, drop_flags=drop_flags)
    trajs = build_trajectories(kept, group_size=group_size, deck_slots=deck_slots,
                               max_trajectories=max_trajectories, seed=seed, grouping=grouping)
    docs = []
    if include_single_protocols:
        docs += [{"doc_key": f"protocol:{p['protocol_id']}", "input_ids": encoder(render_protocol_doc(p))} for p in kept]
    docs += [{"doc_key": f"trajectory:{t['trajectory_id']}", "input_ids": encoder(t["text"])} for t in trajs]
    packs = vp.pack_documents(docs, max_seq_len=max_seq_len, pad_token_id=pad_token_id)
    for p in packs:
        vp.validate_pack(p)
    speedups = [t["metrics"]["speedup_vs_serial"] for t in trajs if t["metrics"].get("speedup_vs_serial")]
    duties = [p["duty_cycle"]["active_duty_cycle"] for p in kept
              if p["duty_cycle"]["active_duty_cycle"] is not None and p["duty_cycle"]["passive_seconds"] > 0]
    report = {
        "n_input": len(records), "n_kept": len(kept), "dropped": dropped, "n_trajectories": len(trajs),
        "median_serial_duty_cycle_with_waits": _median(duties),
        "median_trajectory_speedup": _median(speedups),
        "median_trajectory_arm_utilization": _median([t["metrics"]["arm_utilization"] for t in trajs if t["metrics"]["arm_utilization"]]),
        "padding_tiers": _count(p["time_padding"]["tier"] for p in kept),
        "packing": vp.packing_stats(packs),
    }
    return {"protocols": kept, "trajectories": trajs, "packs": packs, "report": report}


def write_corpus(corpus: Mapping[str, Any], out_dir: str | Path) -> dict[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {k: str(out / f"{k}.jsonl") for k in ("protocols", "trajectories", "packed")}
    with open(paths["protocols"], "w", encoding="utf-8") as f:
        for p in corpus["protocols"]:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    with open(paths["trajectories"], "w", encoding="utf-8") as f:
        for t in corpus["trajectories"]:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    with open(paths["packed"], "w", encoding="utf-8") as f:
        for p in corpus["packs"]:
            f.write(json.dumps(p.to_dict()) + "\n")
    paths["report"] = str(out / "report.json")
    Path(paths["report"]).write_text(json.dumps(corpus["report"], indent=2) + "\n", encoding="utf-8")
    return paths


def _median(xs: Sequence[float]) -> float | None:
    xs = sorted(xs)
    if not xs:
        return None
    m = len(xs) // 2
    return round(xs[m] if len(xs) % 2 else (xs[m - 1] + xs[m]) / 2, 4)


def _count(xs: Iterable[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for x in xs:
        out[x] = out.get(x, 0) + 1
    return out
