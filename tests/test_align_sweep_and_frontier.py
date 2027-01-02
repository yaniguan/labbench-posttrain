"""Regression tests for #100 (val/test separation, dedup, tier-1 baseline) and #101 (frontier coverage guards)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from labpt.align import evaluate_deterministic_pairs
from labpt.align.adjudicate import adjudicate, classify_failure_reason
from scripts.align.build_mutation_set import build_dataset, deduplicate_cross_split_pairs
from scripts.align.frontier_agreement import main as frontier_main
from scripts.align.frontier_agreement import summarize_frontier_audit, wilson_ci
from scripts.align.train_verifier import validate_split_paths

REPO = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ #100 tests


def test_train_verifier_slurm_uses_val_split_not_test():
    slurm = (REPO / "scripts" / "align" / "hoffman2" / "train_verifier.slurm").read_text(encoding="utf-8")
    assert "pairs_bio_val.jsonl" in slurm
    assert '--val "$ROOT/data/pairs_bio_test.jsonl"' not in slurm


def test_validate_split_paths_blocks_test_as_val_and_duplicates(tmp_path):
    tr = tmp_path / "pairs_bio_train.jsonl"
    va = tmp_path / "pairs_bio_val.jsonl"
    te = tmp_path / "pairs_bio_test.jsonl"
    for p in (tr, va, te):
        p.write_text("", encoding="utf-8")

    # Good: train + val + optional test
    validate_split_paths(str(tr), str(va))
    validate_split_paths(str(tr), str(va), str(te))

    # Bad: selecting on test split
    with pytest.raises(ValueError, match="test split"):
        validate_split_paths(str(tr), str(te))

    # Explicit override allowed
    validate_split_paths(str(tr), str(te), allow_test_as_val=True)

    # Bad: identical paths
    with pytest.raises(ValueError, match="same file"):
        validate_split_paths(str(tr), str(tr))
    with pytest.raises(ValueError, match="same file"):
        validate_split_paths(str(tr), str(va), str(va))


def test_deduplicate_cross_split_pairs_removes_all_exact_overlaps():
    raw = {
        "train": [
            {"source": "Add 50 uL PBS.", "ir": "step 0: add", "label": "entailed", "mutation": "clean"},
            {"source": "Centrifuge at 500 x g.", "ir": "step 0: centrifuge", "label": "entailed", "mutation": "clean"},
        ],
        "val": [
            {"source": "Add 50 uL PBS.", "ir": "step 0: add", "label": "entailed", "mutation": "clean"},
            {"source": "Mix gently.", "ir": "step 0: mix", "label": "entailed", "mutation": "clean"},
        ],
        "test": [
            {"source": "Centrifuge at 500 x g.", "ir": "step 0: centrifuge", "label": "entailed", "mutation": "clean"},
            {"source": "Mix gently.", "ir": "step 0: mix", "label": "entailed", "mutation": "clean"},
            {"source": "Wash 3 times.", "ir": "step 0: wash", "label": "entailed", "mutation": "clean"},
        ],
    }
    dedup, stats = deduplicate_cross_split_pairs(raw)
    assert stats == {
        "dropped_val_in_train": 1,
        "dropped_test_in_train": 1,
        "dropped_test_in_val": 1,
        "dropped_total": 3,
        "remaining_cross_split_duplicates": 0,
    }
    assert len(dedup["train"]) == 2
    assert len(dedup["val"]) == 1
    assert len(dedup["test"]) == 1


def test_build_dataset_records_zero_cross_split_duplicates(tmp_path):
    # Multiple protocols with identical step text across different protocol_ids force cross-split duplicates pre-dedup.
    protos = [
        {
            "protocol_id": f"proto_{i}",
            "domain": "molecular_biology",
            "origin_type": "real_benchmark",
            "steps": [
                "Add 100 uL PBS to A1.",
                f"Incubate at {25 + i} C for 10 min.",
                "Centrifuge at 5,000g for 5 min.",
            ],
        }
        for i in range(30)
    ]
    summary = build_dataset(protos, tmp_path, domains="bio")
    dedup_info = summary["cross_split_exact_pair_dedup"]
    assert dedup_info["remaining_cross_split_duplicates"] == 0
    assert dedup_info["dropped_total"] > 0

    # Verify files on disk have 0 cross-split exact (source, ir) overlap
    sets = {}
    for sp in ("train", "val", "test"):
        rows = [json.loads(line) for line in (tmp_path / f"pairs_bio_{sp}.jsonl").open(encoding="utf-8")]
        sets[sp] = {(r["source"], r["ir"]) for r in rows}
    assert not (sets["train"] & sets["val"])
    assert not (sets["train"] & sets["test"])
    assert not (sets["val"] & sets["test"])


def test_evaluate_deterministic_pairs_reports_overall_and_per_mutation():
    rows = [
        {
            "source": "Add 50 uL PBS to A1.",
            "ir": "step 0: add | quantities=50000 nL | targets=a1 | reagents=pbs",
            "label": "entailed",
            "mutation": "clean",
        },
        {
            "source": "Add 50 uL PBS to A1.",
            "ir": "step 0: add | quantities=50000000 nL | targets=a1 | reagents=pbs",
            "label": "contradicted",
            "mutation": "unit_swap",
        },
        {
            "source": "Add 50 uL PBS to A1.",
            "ir": "step 0: add | quantities=50000 nL; 300 s | targets=a1 | reagents=pbs",
            "label": "hallucinated",
            "mutation": "invent_number",
        },
    ]
    ev = evaluate_deterministic_pairs(rows)
    assert ev["n"] == 3
    assert ev["accuracy"] == pytest.approx(1.0)
    assert ev["acc_by_mutation"] == {"clean": 1.0, "unit_swap": 1.0, "invent_number": 1.0}
    assert ev["ms_per_pair"] >= 0.0


# ------------------------------------------------------------------ #101 tests


def test_classify_failure_reason_buckets():
    assert classify_failure_reason("error: TimeoutExpired") == "timeout"
    assert classify_failure_reason("error: FileNotFoundError") == "missing_binary"
    assert classify_failure_reason("missing_command: empty") == "missing_command"
    assert classify_failure_reason("no json") == "unparsed_output"
    assert classify_failure_reason("bad json") == "unparsed_output"
    assert classify_failure_reason("invalid label") == "unparsed_output"
    assert classify_failure_reason("nonzero_exit(1): boom") == "nonzero_exit"


def test_adjudicate_handles_missing_command_and_missing_binary_and_retries(tmp_path):
    res_empty = adjudicate([("Add 5 mL water.", "step 0: add")], cmd=(), cache_dir=tmp_path / "c1")
    assert res_empty[0].label is None and res_empty[0].failure_reason == "missing_command"

    res_bin = adjudicate([("Add 5 mL water.", "step 0: add")], cmd=("__nonexistent_binary_xyz__",), cache_dir=tmp_path / "c2")
    assert res_bin[0].label is None and res_bin[0].failure_reason == "missing_binary"

    # Retry test: fail once with non-JSON, succeed on retry 2
    marker = tmp_path / "attempt.txt"
    script = (
        f"import pathlib; p=pathlib.Path({str(marker)!r}); "
        "n=int(p.read_text()) if p.exists() else 0; p.write_text(str(n+1)); "
        'print("not json" if n == 0 else "{\\"label\\": \\"entailed\\", \\"reason\\": \\"ok\\"}")'
    )
    res_retry = adjudicate(
        [("Add 5 mL water.", "step 0: add")],
        cmd=(sys.executable, "-c", script),
        cache_dir=tmp_path / "c3",
        retries=1,
    )
    assert res_retry[0].label == "entailed" and res_retry[0].failure_reason is None


def test_summarize_frontier_audit_emits_null_on_n1_and_records_failure_reasons():
    rows = []
    # Mutation tier: 40 scored, 5 failed (11.1% <= 20%, n >= 30 -> ok)
    for i in range(40):
        rows.append({
            "mutation": "clean",
            "label": "entailed",
            "det": "entailed",
            "frontier": "entailed" if i < 30 else "missing",
            "frontier_reason": "ok",
            "frontier_failure_reason": None,
        })
    for _ in range(5):
        rows.append({
            "mutation": "clean",
            "label": "entailed",
            "det": "entailed",
            "frontier": None,
            "frontier_reason": "error: TimeoutExpired",
            "frontier_failure_reason": "timeout",
        })
    # Parser tier: 1 scored, 99 failed (exact #101 failure mode -> ratios MUST be null!)
    rows.append({
        "mutation": "parser",
        "label": None,
        "det": "entailed",
        "frontier": "missing",
        "frontier_reason": "ok",
        "frontier_failure_reason": None,
    })
    for i in range(99):
        rows.append({
            "mutation": "parser",
            "label": None,
            "det": "entailed",
            "frontier": None,
            "frontier_reason": "no json" if i < 50 else "error: TimeoutExpired",
            "frontier_failure_reason": "unparsed_output" if i < 50 else "timeout",
        })

    rep = summarize_frontier_audit(rows, min_scored=30, max_failure_rate=0.20)
    assert rep["mutation"]["status"] == "ok"
    assert rep["mutation"]["n"] == 40
    assert rep["mutation"]["frontier_failed"] == 5
    assert rep["mutation"]["failure_reasons"] == {"timeout": 5}
    assert rep["mutation"]["frontier_vs_construction"] == pytest.approx(0.75)
    assert rep["mutation"]["frontier_vs_construction_ci95"] == wilson_ci(30, 40)

    assert rep["parser"]["status"] == "insufficient_coverage"
    assert rep["parser"]["n"] == 1
    assert rep["parser"]["frontier_failed"] == 99
    assert rep["parser"]["failure_reasons"] == {"timeout": 49, "unparsed_output": 50}
    assert rep["parser"]["det_vs_frontier"] is None
    assert rep["parser"]["det_vs_frontier_binary"] is None
    assert rep["parser"]["det_vs_frontier_ci95"] is None
    assert rep["audit_status"] == "insufficient_coverage"
    assert rep["failing_tiers"] == ["parser"]


def test_frontier_agreement_cli_fails_when_failure_rate_exceeds_threshold(tmp_path, monkeypatch):
    pairs_p = tmp_path / "pairs.jsonl"
    ir_p = tmp_path / "ir.jsonl"
    out_p = tmp_path / "out.json"
    pairs_p.write_text(
        json.dumps({"protocol_id": "p1", "source": "Add 50 uL PBS to A1.",
                    "ir": "step 0: add | quantities=50000 nL | targets=a1 | reagents=pbs",
                    "label": "entailed", "mutation": "clean"}) + "\n",
        encoding="utf-8",
    )
    ir_p.write_text("", encoding="utf-8")

    # Force adjudicate to fail every call (missing_command)
    import scripts.align.frontier_agreement as fa
    monkeypatch.setattr(fa, "adjudicate", lambda cases, **kw: [
        type("A", (), {"label": None, "reason": "error: TimeoutExpired", "failure_reason": "timeout", "cached": False, "seconds": 0.1})()
        for _ in cases
    ])
    with pytest.raises(SystemExit):
        frontier_main([
            "--pairs", str(pairs_p),
            "--ir", str(ir_p),
            "--n-mutation", "4",
            "--n-parser", "0",
            "--min-scored", "1",
            "--max-failure-rate", "0.2",
            "--cache", str(tmp_path / "cache"),
            "--out", str(out_p),
        ])
    saved = json.loads(out_p.read_text(encoding="utf-8"))
    assert saved["audit_status"] == "insufficient_coverage"
    assert saved["mutation"]["det_vs_frontier"] is None
    assert saved["mutation"]["failure_reasons"] == {"timeout": 1}


def test_committed_frontier_agreement_json_satisfies_101_contract():
    data = json.loads((REPO / "results" / "align" / "frontier_agreement.json").read_text(encoding="utf-8"))
    assert data["audit_status"] == "insufficient_coverage"
    for tier in ("mutation", "parser"):
        assert "n" in data[tier]
        assert "frontier_failed" in data[tier]
        assert "failure_reasons" in data[tier]
        assert isinstance(data[tier]["failure_reasons"], dict)
        assert data[tier]["status"] == "insufficient_coverage"
    # Parser has n=1 < min_scored=30 -> ratios MUST be null
    assert data["parser"]["n"] == 1
    assert data["parser"]["det_vs_frontier"] is None
    assert data["parser"]["det_vs_frontier_binary"] is None
