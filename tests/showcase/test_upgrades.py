"""Tests for the compact recovery prompt, the random-batch design reference, the generation engine,
the novel-latent subset, the staged pilot, and the live-metrics writer."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from labpt.showcase.datasets import compute_latent_novel, latent_fingerprint, latent_novel_ids, prompt_violations, write_jsonl
from labpt.showcase.evaluation import summarize_with_subsets
from labpt.showcase.prompts import format_prompt, parse_task_text, public_input, render_task, task_view
from labpt.showcase.skill2_recovery import generate_skill2_item, heuristic_solve, teacher_solve, verify_skill2
from labpt.showcase.skill2_recovery.compact import (
    compact_input,
    decode_positions,
    encode_positions,
    expand_input,
    parse_compact,
    render_compact,
)
from labpt.showcase.skill3_design import generate_skill3_item
from labpt.showcase.skill3_design.verifier import random_batch_reference, verify_skill3

ROOT = Path(__file__).resolve().parents[2]


def _script(name: str):
    path = ROOT / "scripts" / "showcase" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"showcase_up_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def recovery_items():
    return [generate_skill2_item(s, split) for s, split in ((1, "dev"), (2, "test_ood"), (3, "train_sft"), (4, "dev"))]


# --------------------------------------------------------------------------- compact recovery prompt


def test_tiprack_ranges_roundtrip():
    pos = ["A1", "B1", "C1", "D1", "E1", "F1", "G1", "H1", "A2", "B2", "D2"]
    enc = encode_positions(pos)
    assert enc == "A1-B2,D2"
    assert decode_positions(enc) == pos
    assert encode_positions(["B1", "A1"]) == ["B1", "A1"]  # not column-major: kept as a list


def test_compact_view_roundtrips_exactly_and_is_shorter(recovery_items):
    for it in recovery_items:
        view = task_view(it)
        text = render_task(it)
        assert parse_task_text("recovery", text) == json.loads(json.dumps(view))
        assert len(text) < 0.6 * len(json.dumps(public_input(it), separators=(",", ":")))
        assert prompt_violations({**it, "messages": format_prompt(it)}) == []


def test_expanded_input_keeps_every_channel_within_rounding(recovery_items):
    for it in recovery_items:
        raw = public_input(it)
        exp = expand_input(compact_input(raw))
        assert exp["well_targets"] == raw["well_targets"]
        assert exp["deck_initial"] == raw["deck_initial"]
        assert exp["protocol"] == raw["protocol"]
        assert len(exp["trace"]) == len(raw["trace"])
        for a, b in zip(raw["trace"], exp["trace"], strict=True):
            assert a["step"] == b["step"] and a["op"] == b["op"]
            if a["op"] == "survey":
                for w, h in a["lld_heights_mm"].items():
                    assert abs(b["lld_heights_mm"][w] - h) <= 0.0051
                continue
            for k in ("pipette", "src", "dst", "well", "position", "tip_present", "vol_requested", "wavelength_nm"):
                assert a.get(k) == b.get(k), k
            for k, tol in (("lld_height_mm", 0.0051), ("lld_expected_mm", 0.011), ("grav_mg", 0.0051)):
                if k in a:
                    assert abs(a[k] - b[k]) <= tol, k
            for k in ("pressure_peak_kPa", "pressure_plateau_kPa"):
                if k in a and a[k] > 0:
                    assert abs(a[k] - b[k]) / a[k] <= 0.006
            if a.get("temp_c"):
                assert abs(a["temp_c"][0] - b["temp_c"][0]) <= 0.0051


def test_teacher_and_heuristic_scores_survive_the_compact_view(recovery_items):
    for it in recovery_items:
        exp = dict(it, input=dict(it["input"], **expand_input(task_view(it))))
        for solve in (teacher_solve, heuristic_solve):
            raw = verify_skill2(it, solve(it))["total"]
            cmp_ = verify_skill2(it, solve(exp))["total"]
            assert cmp_ >= raw - 0.15


def test_unknown_trace_rows_fall_back_to_json(recovery_items):
    it = recovery_items[0]
    raw = public_input(it)
    raw = dict(raw, trace=[*raw["trace"][:2], {"step": 99, "op": "mix", "pipette": "left", "well": "1:A1", "reps": 3}, *raw["trace"][2:]])
    view = compact_input(raw)
    assert any(line.startswith("J ") for line in view["trace"])
    assert parse_compact(render_compact(view)) == json.loads(json.dumps(view))
    assert expand_input(view)["trace"][2]["op"] == "mix"


# --------------------------------------------------------------------------- design reward reference


def test_random_batch_reference_is_stored_and_deterministic():
    it = generate_skill3_item(5, "dev")
    h = it["hidden"]
    assert {"f_rand_batch", "info_rand"} <= set(h)
    from labpt.showcase.skill3_design import landscape_from_item

    again = random_batch_reference(landscape_from_item(it), it)
    assert again["f_rand_batch"] == pytest.approx(h["f_rand_batch"])
    assert h["incumbent"]["f_true"] <= h["f_rand_batch"] < h["f_star"]
    assert "f_rand_batch" not in json.dumps(public_input(it))


def test_random_batches_score_near_zero_and_oracle_stays_one():
    from labpt.showcase.controls import s3_center_format, s3_random_schema

    items = [generate_skill3_item(s, "dev") for s in range(6)]
    oracle = [verify_skill3(it, it["oracle_output"])["total"] for it in items]
    rand = [verify_skill3(it, s3_random_schema(it))["total"] for it in items]
    center = [verify_skill3(it, s3_center_format(it))["total"] for it in items]
    assert min(oracle) >= 0.99
    assert np.mean(rand) < 0.3 and np.mean(center) < 0.3


def test_verifier_computes_missing_reference_like_the_generator():
    it = generate_skill3_item(7, "dev")
    stripped = json.loads(json.dumps(it))
    del stripped["hidden"]["f_rand_batch"], stripped["hidden"]["info_rand"]
    out = it["teacher_output"]
    assert verify_skill3(stripped, out)["total"] == pytest.approx(verify_skill3(it, out)["total"])


# --------------------------------------------------------------------------- generation engine


def test_rollout_engine_logprobs_match_forward_pass():
    torch = pytest.importorskip("torch")
    from posttrain.tiny import build_tiny_lm

    from labpt.showcase.gen_engine import RolloutEngine

    model, tok = build_tiny_lm(seed=0, n_layer=2, n_embd=64, n_positions=256)
    eng = RolloutEngine("hf")
    rows = eng(model, tok, ["hello world", "hello world hello world again"], [{"i": 0}, {"i": 1}], 3, 12, 0.8, 0)
    assert len(rows) == 6 and [r.group_id for r in rows] == [0, 0, 0, 1, 1, 1]
    model.eval()
    for r in rows:
        assert len(r.gen_logprobs) == sum(r.completion_mask)
        ids = torch.tensor([r.input_ids])
        pl = r.completion_mask.index(1)
        with torch.no_grad():
            lp = torch.log_softmax(model(ids).logits[0].float() / 0.8, -1)
        ref = [float(lp[pl - 1 + j, r.input_ids[pl + j]]) for j in range(len(r.input_ids) - pl)]
        assert np.allclose(ref, r.gen_logprobs, atol=1e-4)


def test_engine_falls_back_on_error(monkeypatch):
    pytest.importorskip("torch")
    from posttrain.tiny import build_tiny_lm

    import labpt.showcase.gen_engine as ge

    model, tok = build_tiny_lm(seed=0, n_layer=2, n_embd=64, n_positions=256)
    eng = ge.RolloutEngine("hf")

    def boom(*a, **k):
        raise RuntimeError("engine failure")

    monkeypatch.setattr(ge, "hf_batched_generate", boom)
    rows = eng(model, tok, ["hi there"], None, 2, 6, 1.0, 0)
    assert len(rows) == 2 and eng.engine == "legacy"
    assert ge.resolve_engine("auto") in ("hf", "vllm")


def test_fast_generator_matches_output_layout():
    pytest.importorskip("torch")
    from posttrain.tiny import build_tiny_lm

    from labpt.showcase.gen_engine import FastGenerator

    model, tok = build_tiny_lm(seed=0, n_layer=2, n_embd=64, n_positions=256)
    out = FastGenerator(model, tok, engine="hf", max_context=256).generate(["a b c", "a"], 8, temperature=0.7, num_samples=2)
    assert [len(o) for o in out] == [2, 2]
    assert set(out[0][0]) == {"text", "n_tokens", "truncated", "prompt_truncated", "latency_s"}


# --------------------------------------------------------------------------- novel-latent subset


def test_latent_novel_subset(tmp_path):
    def row(i, split, lat):
        return {"id": f"p-{split}-{i}", "skill": "protocol", "split": split, "latent_tuple": lat}

    write_jsonl(tmp_path / "protocol" / "train_sft.jsonl", [row(0, "train_sft", ["a", 1]), row(1, "train_sft", ["b", 2])])
    write_jsonl(tmp_path / "protocol" / "train_grpo.jsonl", [row(0, "train_grpo", ["c", 3])])
    write_jsonl(tmp_path / "protocol" / "dev.jsonl", [row(0, "dev", ["a", 1]), row(1, "dev", ["c", 3]), row(2, "dev", ["z", 9])])
    res = compute_latent_novel(tmp_path, "protocol")
    assert res["splits"]["dev"]["novel_ids"] == ["p-dev-2"]
    assert latent_novel_ids(tmp_path, "protocol", "dev") == {"p-dev-2"}
    assert latent_fingerprint(row(0, "dev", ["a", 1])) == latent_fingerprint(row(5, "train_sft", ["a", 1]))
    recs = [{"id": f"p-dev-{i}", "total": t, "strict_pass": t > 0.5, "parsed": True} for i, t in enumerate((1.0, 0.0, 0.2))]
    s = summarize_with_subsets(recs, "protocol", "dev", tmp_path)
    assert s["n_items"] == 3 and s["latent_novel"]["n_items"] == 1 and s["latent_novel"]["mean_reward"] == pytest.approx(0.2)
    assert "latent_novel" not in summarize_with_subsets(recs, "design", "dev", tmp_path)


# --------------------------------------------------------------------------- staged job helpers


def test_pilot_and_full_dry_runs(capsys):
    pilot = _script("pilot")
    assert pilot.main(["--stage", "all", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "train_sft.py" in out and "--lora" in out and "filter_grpo_prompts.py" in out and "--engine" in out
    full = _script("full_run")
    assert full.main(["--stage", "full_grpo_s0", "--dry-run", "--config", str(ROOT / "configs/showcase/full.yaml")]) == 0


def test_live_metrics_snapshot(tmp_path):
    lm = _script("live_metrics")
    stages, runs = tmp_path / "stages", tmp_path / "runs" / "r1"
    stages.mkdir()
    runs.mkdir(parents=True)
    (stages / "JOB_START").write_text("1000\n")
    (stages / "CURRENT").write_text("pilot_sft\n")
    (stages / "setup.done").write_text("{}")
    (runs / "steps.jsonl").write_text(json.dumps({"type": "run_meta"}) + "\n" + json.dumps({"step": 3, "stage": "sft", "loss": 0.5}) + "\n")
    out = tmp_path / "live.json"
    assert lm.main(["--stages", str(stages), "--runs", str(tmp_path / "runs"), "--out", str(out), "--gpu-csv", str(tmp_path / "none.csv")]) == 0
    snap = json.loads(out.read_text())
    assert snap["current_stage"] == "pilot_sft" and snap["latest"]["step"] == 3 and snap["stages"]["done"] == ["setup"]
    assert snap["est_spend_usd"] > 0


def test_closed_loop_reference_mode(tmp_path):
    from labpt.showcase.skill1_protocol import generate_skill1_item

    data = tmp_path / "data"
    write_jsonl(data / "design" / "test_id.jsonl", [generate_skill3_item(0, "test_id")])
    write_jsonl(data / "protocol" / "test_id.jsonl", [generate_skill1_item(0, "test_id")])
    write_jsonl(data / "recovery" / "test_id.jsonl", [generate_skill2_item(0, "test_id")])
    for skill in ("design", "protocol", "recovery"):
        rows = [json.loads(x) for x in (data / skill / "test_id.jsonl").read_text().splitlines()]
        if skill == "design":
            rows[0]["sft_target"] = rows[0]["teacher_output"]
        write_jsonl(data / skill / "test_id.jsonl", rows)
    demo = _script("demo_closed_loop")
    assert demo.main(["--data", str(data), "--n-scenarios", "1", "--policies", "oracle", "teacher", "--out", str(tmp_path / "o")]) == 0
    rep = json.loads((tmp_path / "o" / "closed_loop.json").read_text())
    assert rep["mode"] == "reference" and rep["by_policy"]["oracle"]["accepted"] == 1
    assert rep["scenarios"][0]["regret_final"] <= rep["scenarios"][0]["regret_start"]
