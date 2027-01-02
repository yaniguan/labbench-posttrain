"""Regression test for #106: every interleaved Operator evaluation honors --eval-max-new-tokens."""
from __future__ import annotations

import ast
import importlib.util
import inspect
import json
from pathlib import Path

RUNNER = Path(__file__).resolve().parents[1] / "scripts" / "posttrain" / "run_interleaved_varlen_operator_gpu.py"


def _load_runner():
    spec = importlib.util.spec_from_file_location("run_interleaved_varlen_operator_gpu", RUNNER)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_every_checkpoint_evaluation_passes_eval_max_new_tokens() -> None:
    tree = ast.parse(RUNNER.read_text(encoding="utf-8"))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "evaluate_operator_checkpoint"
    ]
    # base, naive padded SFT, varlen cu_seqlens SFT, and varlen SFT + GDPO
    assert len(calls) == 4
    missing = [node.lineno for node in calls if "eval_max_new_tokens" not in {kw.arg for kw in node.keywords}]
    assert missing == [], f"evaluate_operator_checkpoint calls without eval_max_new_tokens at lines {missing}"


def test_smoke_run_records_one_eval_budget_for_all_arms(tmp_path: Path, monkeypatch) -> None:
    runner = _load_runner()
    seen: list[int] = []
    original = runner.evaluate_operator_checkpoint
    signature = inspect.signature(original)

    def spy(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        seen.append(int(bound.arguments["eval_max_new_tokens"]))
        return original(*args, **kwargs)

    monkeypatch.setattr(runner, "evaluate_operator_checkpoint", spy)
    out_dir = tmp_path / "results"
    summary = runner.main(
        [
            "--smoke",
            "--eval-max-new-tokens",
            "1792",
            "--rollout-max-new-tokens",
            "1792",
            "--out-dir",
            str(out_dir),
            "--checkpoint-root",
            str(tmp_path / "ckpts"),
        ]
    )
    # Smoke runs cap generation at 24 tokens; an omitted argument would show up as the 1024 default.
    assert len(seen) == 4
    assert seen == [24, 24, 24, 24]
    assert summary["token_budgets"] == {"eval_max_new_tokens": 24, "rollout_max_new_tokens": 24}
    report = json.loads((out_dir / "seed_0_report.json").read_text(encoding="utf-8"))
    assert set(report["token_budgets"]["eval_max_new_tokens_by_arm"]) == {
        "naive_padded_traj_sft",
        "varlen_cuseqlens_traj_sft",
        "varlen_cuseqlens_sft_gdpo",
    }
    assert set(report["token_budgets"]["eval_max_new_tokens_by_arm"].values()) == {24}
