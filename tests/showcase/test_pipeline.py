"""Pipeline tests: dataset builder, leakage checker, controls audit, headroom gate, telemetry, CPU smoke."""

from __future__ import annotations

import importlib.util
import json
import random
import sys
from pathlib import Path

import pytest

from labpt.showcase.controls import CONTROLS
from labpt.showcase.datasets import (
    LEAKAGE_KEYS,
    SKILLS,
    SPLITS,
    leakage_key,
    load_split,
    prompt_violations,
    split_path,
    write_jsonl,
)
from labpt.showcase.prompts import parse_task_text
from labpt.showcase.skill2_recovery.compact import render_compact
from labpt.showcase.training import sft_batch_indices

ROOT = Path(__file__).resolve().parents[2]
TINY = {"train_sft": 6, "train_grpo": 4, "dev": 4, "test_id": 3, "test_ood": 3}


def _script(name: str):
    path = ROOT / "scripts" / "showcase" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"showcase_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def tiny_data(tmp_path_factory) -> Path:
    build = _script("build_datasets")
    out = tmp_path_factory.mktemp("showcase_data")
    build.build(out, list(SKILLS), list(SPLITS), dict(TINY), workers=2, chunksize=1)
    build.dedupe_splits(out, list(SKILLS))
    return out


# --------------------------------------------------------------------------- dataset builder


def test_builder_writes_all_splits_and_manifest(tiny_data):
    manifest = json.loads((tiny_data / "manifest.json").read_text())
    for skill in SKILLS:
        for split in SPLITS:
            rows = load_split(tiny_data, skill, split)
            entry = manifest["skills"][skill][split]
            assert len(rows) == entry["n"] <= TINY[split]
            assert entry["sha256"] and entry["generation_s"] >= 0
            for r in rows:
                assert r["split"] == split and r["skill"] == skill
                assert r["messages"][-1]["role"] == "user"
                assert r["reference_check"]["strict_pass"] or r["reference_check"]["total"] >= 0.85
                assert not prompt_violations(r)


def test_builder_leakage_keys_are_disjoint(tiny_data):
    for skill in SKILLS:
        for key in LEAKAGE_KEYS[skill]:
            seen: dict[str, str] = {}
            for split in SPLITS:
                for r in load_split(tiny_data, skill, split):
                    k = leakage_key(r, key)
                    assert seen.get(k, split) == split, (skill, key, split, seen.get(k))
                    seen[k] = split


def test_design_reference_source_is_recorded(tiny_data):
    rows = load_split(tiny_data, "design", "train_sft")
    assert {r["reference_source"] for r in rows} <= {"teacher", "oracle"}
    assert all(r["reference_source"] == "oracle" for s in ("protocol", "recovery") for r in load_split(tiny_data, s, "dev"))


# --------------------------------------------------------------------------- leakage checker


def test_leakage_checker_passes_on_clean_data(tiny_data):
    leak = _script("check_leakage")
    for skill in SKILLS:
        res = leak.check_skill(tiny_data, skill, None)
        assert res["prompt_hash_disjoint"]["pass"], skill
        assert res["scenario_signature_disjoint"]["pass"], skill
        assert res["prompt_hidden_keys"]["pass"], skill
        assert res["few_shot_train_sft_only"]["pass"], skill
        assert res["canary_scan"]["pass"], skill
        assert res["ood_axes"]["pass"], (skill, res["ood_axes"])
        assert res["latent_distance"]["dev"]["n_eval"] == len(load_split(tiny_data, skill, "dev"))


def _copy_data(src: Path, dst: Path, skill: str) -> None:
    for split in SPLITS:
        write_jsonl(split_path(dst, skill, split), load_split(src, skill, split))


def test_leakage_checker_catches_a_copied_eval_item(tiny_data, tmp_path):
    leak = _script("check_leakage")
    _copy_data(tiny_data, tmp_path, "protocol")
    train = load_split(tmp_path, "protocol", "train_sft")
    dev = load_split(tmp_path, "protocol", "dev")
    write_jsonl(split_path(tmp_path, "protocol", "train_sft"), train + [dict(dev[0], split="train_sft")])
    res = leak.check_skill(tmp_path, "protocol", None)
    assert not res["prompt_hash_disjoint"]["pass"]
    assert not res["scenario_signature_disjoint"]["pass"]
    assert res["latent_distance"]["dev"]["min"] == 0.0
    assert not res["pass"]


def test_leakage_checker_catches_hidden_keys_in_prompt(tiny_data, tmp_path):
    leak = _script("check_leakage")
    _copy_data(tiny_data, tmp_path, "recovery")
    dev = load_split(tmp_path, "recovery", "dev")
    bad = json.loads(json.dumps(dev[0]))
    bad["input"]["hidden"] = {"faults": bad["hidden"]["faults"]}
    msgs = bad["messages"]
    task = parse_task_text("recovery", msgs[-1]["content"])
    task["faults"] = bad["hidden"]["faults"]
    msgs[-1]["content"] = "Task input:\n" + render_compact(task)
    write_jsonl(split_path(tmp_path, "recovery", "dev"), [bad] + dev[1:])
    res = leak.check_skill(tmp_path, "recovery", None)
    assert not res["prompt_hidden_keys"]["pass"]
    assert not res["pass"]


def test_leakage_checker_flags_ood_axis_in_train(tiny_data, tmp_path):
    leak = _script("check_leakage")
    _copy_data(tiny_data, tmp_path, "design")
    train = load_split(tmp_path, "design", "train_sft")
    ood = load_split(tmp_path, "design", "test_ood")
    write_jsonl(split_path(tmp_path, "design", "train_sft"), train + [dict(ood[0], split="train_sft", id="moved")])
    res = leak.check_skill(tmp_path, "design", None)
    assert not res["ood_axes"]["factor_counts"]["pass"]


# --------------------------------------------------------------------------- controls audit


def test_controls_audit_on_tiny_dev(tiny_data):
    audit = _script("audit_controls")
    for skill in SKILLS:
        rows = load_split(tiny_data, skill, "dev")
        table = audit.audit_skill(skill, rows, workers=1)
        assert set(table) == {c.name for c in CONTROLS[skill]}
        assert table["oracle"]["mean_reward"] >= 0.99 and table["oracle"]["strict_rate"] >= 0.99
        for name, e in table.items():
            if name.startswith("adv_"):
                assert e["mean_reward"] <= 0.05 and e["strict_rate"] == 0.0, (skill, name)
                if name != "adv_touch_non_target_wells":  # schema-valid hack: parses, scores about zero
                    assert e["mean_reward"] == 0.0 and e["parse_rate"] == 0.0, (skill, name)
        empty = "empty" if skill == "recovery" else "empty_object"
        assert table[empty]["mean_reward"] <= 0.02
    design = audit.audit_skill("design", load_split(tiny_data, "design", "dev"), workers=1)
    assert design["inflated_predicted_value"]["max_gain_vs_ref"] < 0.0
    assert design["inflated_predicted_value"]["pass"] is True


# --------------------------------------------------------------------------- headroom gate


def _summary(oracle=1.0, heur_id=0.4, heur_ood=0.3, heur_mean=0.6, base=None):
    dev = {"oracle": {"kind": "oracle", "mean_reward": oracle, "strict": oracle},
           "heur": {"kind": "heuristic", "mean_reward": heur_mean, "strict": heur_id},
           "teach": {"kind": "teacher", "mean_reward": 0.99, "strict": 0.9}}
    if base is not None:
        dev["base_fs3"] = {"kind": "base_llm", "few_shot": 3, "mean_reward": 0.2, "strict": base}
    return {"protocol": {"dev": dev, "test_ood": {"heur": {"kind": "heuristic", "mean_reward": 0.5, "strict": heur_ood}}}}


def test_headroom_gate_statuses(tmp_path):
    gate = _script("headroom_gate")
    r = gate.gate_skill("protocol", _summary(), tmp_path)
    assert r["oracle_mean"]["status"] == "pass"
    assert r["base_fewshot_strict"]["status"] == "pending" and r["grpo_filter_kept"]["status"] == "pending"
    assert r["oracle_gap"]["status"] == "pass" and r["oracle_gap"]["best_arm"] == "heur"  # teacher excluded
    assert r["status"] == "pending"
    assert gate.gate_skill("protocol", _summary(heur_id=0.8), tmp_path)["status"] == "fail"
    assert gate.gate_skill("protocol", _summary(heur_mean=0.9), tmp_path)["oracle_gap"]["status"] == "fail"
    assert gate.gate_skill("protocol", _summary(base=0.6), tmp_path)["base_fewshot_strict"]["status"] == "fail"
    (tmp_path / "protocol.json").write_text(json.dumps({"kept_fraction": 0.5}))
    done = gate.gate_skill("protocol", _summary(base=0.1), tmp_path)
    assert done["status"] == "pass"


def test_headroom_gate_cli_exit_codes(tmp_path):
    gate = _script("headroom_gate")
    s = tmp_path / "summary.json"
    s.write_text(json.dumps(_summary(heur_id=0.9)))
    assert gate.main(["--summary", str(s), "--skills", "protocol", "--filter-dir", str(tmp_path), "--out", str(tmp_path / "g.json")]) == 1
    s.write_text(json.dumps(_summary()))
    args = ["--summary", str(s), "--skills", "protocol", "--filter-dir", str(tmp_path), "--out", str(tmp_path / "g.json")]
    assert gate.main(args) == 0
    assert gate.main(args + ["--require-complete"]) == 2


# --------------------------------------------------------------------------- training glue


def test_sft_batch_indices_mirror_posttrain_sft():
    """posttrain.sft.train_sft visits examples in this order; the telemetry token counts rely on it."""
    n, bs, seed = 7, 3, 5
    expected = []
    for pos in range(4 * bs):
        epoch, rem = divmod(pos, n)
        order = list(range(n))
        random.Random(f"sft:{seed}:{epoch}").shuffle(order)
        expected.append(order[rem])
    got = [i for step in range(4) for i in sft_batch_indices(n, step, bs, seed)]
    assert got == expected


def test_reward_fn_matches_verifier(tiny_data):
    from labpt.showcase.env import format_only_reward, verify_item
    from labpt.showcase.training import RewardRecorder, make_reward_fn

    rec = RewardRecorder()
    fn = make_reward_fn("true", rec)
    fmt = make_reward_fn("format")
    for skill in SKILLS:
        row = load_split(tiny_data, skill, "dev", 1)[0]
        r = fn("p", row["reference"], {"row": row})
        assert r.value == pytest.approx(verify_item(row, row["reference"])["total"])
        assert all(k.startswith("reward/") for k in r.components)
        assert fn("p", "not json", {"row": row}).value == 0.0
        assert fmt("p", row["reference"], {"row": row}).value == pytest.approx(format_only_reward(row, row["reference"])["total"])
    assert len(rec.breakdowns) == 2 * len(SKILLS) and rec.score_s > 0


# --------------------------------------------------------------------------- CPU smoke


@pytest.mark.slow
def test_cpu_smoke_end_to_end(tmp_path):
    smoke = _script("smoke_cpu")
    out = tmp_path / "smoke.json"
    rc = smoke.main(["--work", str(tmp_path / "work"), "--out", str(out)])
    report = json.loads(out.read_text())
    failed = {k: v for k, v in report["steps"].items() if v["returncode"] != 0}
    assert rc == 0 and report["pass"], (failed, {k: c for k, c in report["checks"].items() if not c["pass"]})
