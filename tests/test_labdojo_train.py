"""LabDojo SFT + multi-turn GRPO entry point (scripts/train_labdojo_gpu.py).

Tests that run the entry point need LabDojo and skip unless it is importable
(LABDOJO_ROOT=<checkout of the pinned commit>, or `pip install -e '.[labdojo]'`).
The argument, split and profiling checks that do not need LabDojo always run.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from posttrain import labdojo_bridge as lb
from posttrain import labdojo_train as lt

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "train_labdojo_gpu.py"

needs_labdojo = pytest.mark.skipif(
    not lb.labdojo_available(),
    reason=f"LabDojo {lb.LABDOJO_VERSION} not found: set LABDOJO_ROOT to a checkout of {lb.LABDOJO_COMMIT} "
    f"or run {lb.LABDOJO_INSTALL}",
)


def _load_script():
    spec = importlib.util.spec_from_file_location("train_labdojo_gpu", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_entry_point_help_works_without_labdojo():
    out = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    for flag in ("--model", "--lora", "--seeds", "--eval-episode-seeds", "--tiny"):
        assert flag in out.stdout


def test_entry_point_exits_2_when_labdojo_is_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("LABDOJO_ROOT", str(tmp_path))
    monkeypatch.setattr(lb, "_CACHE", {})
    mod = _load_script()
    assert mod.main(["--tiny", "--out", str(tmp_path / "out")]) == 2


def test_group_advantages_zero_when_rewards_are_equal():
    assert lt.group_advantages([0.0, 0.0, 0.0]) == [0.0, 0.0, 0.0]
    adv = lt.group_advantages([1.0, 0.0])
    assert adv[0] > 0 > adv[1]


def test_strip_thinking_removes_leading_block_only():
    assert lt.strip_thinking('<think>\nplan\n</think>\n{"submit": {}}') == '{"submit": {}}'
    assert lt.strip_thinking('{"submit": {}}') == '{"submit": {}}'


def test_nvidia_smi_sampler_reports_unavailable_without_gpu(tmp_path):
    s = lt.NvidiaSmiSampler(0.1).start()
    summary = s.stop(tmp_path / "nvidia_smi.jsonl")
    if not s.available:
        assert summary["samples"] == 0 and summary["utilization_mean_pct"] is None


@needs_labdojo
def test_split_seeds_requires_dev_for_train_and_public_for_eval():
    ok = lt.split_seeds([0, 1], [2000, 2001])
    assert ok["train_split"] == "dev" and ok["eval_split"] == "public"
    with pytest.raises(ValueError, match="public split"):
        lt.split_seeds([0], [5])
    with pytest.raises(ValueError, match="dev split"):
        lt.split_seeds([2000], [2001])
    with pytest.raises(ValueError, match="dev split"):
        lt.split_seeds([10000], [2001])


@needs_labdojo
def test_reference_episode_scores_only_after_replay_and_tampering_is_rejected():
    from posttrain.tiny import build_tiny_lm

    model, tok = build_tiny_lm(seed=0, n_positions=8192)
    scorer = lb.LabDojoVerifiedReward()
    ref = lb.reference_episode("balance", 0)
    grade = scorer.score_record(ref["record"], ref["spec"])
    assert grade is not None and grade["reward"] == 1
    ro = lt.Rollout("balance", 0, record=ref["record"], spec=ref["spec"])
    tamper = lt.tamper_check([ro])
    assert tamper == {"records": 2, "rejected": 2}
    del model, tok


@needs_labdojo
def test_cpu_smoke_of_training_entry_point(tmp_path):
    out = tmp_path / "smoke"
    cmd = [sys.executable, str(SCRIPT), "--tiny", "--lora", "--device", "cpu", "--seeds", "0",
           "--tasks", "balance", "--train-episode-seeds", "0", "--eval-episode-seeds", "2000",
           "--sft-steps", "3", "--grpo-steps", "1", "--group-size", "2", "--prompts-per-step", "1",
           "--max-new-tokens", "12", "--max-turns", "4", "--out", str(out)]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    s = json.loads((out / "seed0" / "summary.json").read_text())
    assert s["lora"]["enabled"] is True
    assert s["trainable_parameters"] < s["total_parameters"]
    assert set(s["evaluation"]) == {"heldout_before_sft", "heldout_after_sft", "heldout_after_grpo"}
    for ev in s["evaluation"].values():
        assert ev["episodes"] == 1
        for key in ("strict_pass", "parse_failures", "rejected", "tamper_check"):
            assert key in ev
        assert ev["tamper_check"]["rejected"] == ev["tamper_check"]["records"]
    g = s["grpo"]["totals"]
    assert g["rollouts"] == 2 and g["verified"] + g["rejected"] == g["rollouts"]
    assert all(len(h["pairs"]) == 1 for h in s["grpo"]["history"])
    for stage in ("sft", "grpo"):
        prof = out / "seed0" / "profile" / stage
        assert (prof / "steps.jsonl").is_file() and (prof / "summary.json").is_file()
        assert (prof / "trace.json").is_file()
    assert (out / "seed0" / "profile" / "nvidia_smi.jsonl").is_file()
