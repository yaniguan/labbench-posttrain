"""Regression tests for PR #108 review fixes.

Covers:
1. ``profile_summary.py`` reading ``step_time_s``, ``fwd_bwd_s``, ``opt_s`` from ``row["extra"]``
   (as written by ``ShowcaseStepLogger``) and emitting relative paths when under cwd.
2. ``full_run.py --stage profile`` never combining ``--nvtx`` with ``--profile`` (plus
   ``profile_nsys.sh`` fallback and ``train_sft.py`` guard).
3. ``demo_closed_loop.py`` enforcing ``validate_schema``, ``len(next_batch) == batch_size``,
   and protocol/recovery QC gating on Round 2 before crediting ``regret_final``.
4. ``install_rollout_engine`` / ``RolloutEngine.close`` / context manager / ``uninstall_rollout_engine``
   restoring ``posttrain.grpo.generate_rollouts``, and ``train_grpo.main`` restoring both
   ``posttrain.grpo.generate_rollouts`` and ``posttrain.rl_common.ROLLOUT_MAX_CONTEXT`` in ``finally``.
5. Minor fixes: ``SFTTelemetry`` scheduled LR, ``peak_mem_gb`` macOS/Linux scaling,
   ``GRPOTelemetry.patch_trainer`` signature binding, ``live_metrics.py`` ``extra`` fallback,
   and ``docs/showcase/README.md`` / ``results/showcase/final/profile_summary.md`` hygiene.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

from labpt.showcase.datasets import write_jsonl
from labpt.showcase.skill1_protocol import generate_skill1_item
from labpt.showcase.skill2_recovery import generate_skill2_item
from labpt.showcase.skill3_design import generate_skill3_item
from labpt.showcase.telemetry import ShowcaseStepLogger

ROOT = Path(__file__).resolve().parents[2]


def _script(name: str):
    path = ROOT / "scripts" / "showcase" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"showcase_review_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- 1. profile_summary + extra


def test_profile_summary_reads_extra_step_timings_and_phase_fractions(tmp_path):
    ps = _script("profile_summary")
    runs = tmp_path / "runs"
    grpo_log = runs / "grpo_s0" / "steps.jsonl"
    sft_log = runs / "sft" / "steps.jsonl"

    with ShowcaseStepLogger(grpo_log, run_meta={"stage": "grpo"}) as log:
        # Step 0 (warm-up, skipped by run_stats when >1 step)
        log.log(0, "grpo", rollout_s=99.0, score_s=1.0, train_s=10.0, tokens_per_s=100.0,
                gpu_mem_peak_gb=40.0, step_time_s=110.0, fwd_bwd_s=9.0, opt_s=1.0)
        # Steps 1-2: ShowcaseStepLogger puts step_time_s, fwd_bwd_s, opt_s into row["extra"].
        log.log(1, "grpo", rollout_s=10.0, score_s=0.5, train_s=39.5, tokens_per_s=4000.0,
                gpu_mem_peak_gb=42.0, step_time_s=50.0, fwd_bwd_s=39.0, opt_s=0.5)
        log.log(2, "grpo", rollout_s=12.0, score_s=0.5, train_s=47.5, tokens_per_s=4200.0,
                gpu_mem_peak_gb=43.0, step_time_s=60.0, fwd_bwd_s=47.0, opt_s=0.5)

    with ShowcaseStepLogger(sft_log, run_meta={"stage": "sft"}) as log:
        log.log(0, "sft", train_s=12.0, tokens_per_s=5000.0, gpu_mem_peak_gb=30.0, step_time_s=12.0)
        log.log(1, "sft", train_s=8.0, tokens_per_s=5900.0, gpu_mem_peak_gb=31.0, step_time_s=8.0)

    # Confirm ShowcaseStepLogger indeed wrote step_time_s / fwd_bwd_s / opt_s under "extra".
    raw = [json.loads(line) for line in grpo_log.read_text().splitlines() if line.strip()]
    assert "step_time_s" not in raw[2] and raw[2]["extra"]["step_time_s"] == 50.0
    assert raw[2]["extra"]["fwd_bwd_s"] == 39.0 and raw[2]["extra"]["opt_s"] == 0.5

    out = tmp_path / "profile"
    assert ps.main(["--out", str(out), "--runs", str(runs)]) == 0
    rep = json.loads((out / "summary.json").read_text())
    by_stage = {r["stage"]: r for r in rep["runs"]}

    g = by_stage["grpo"]
    assert g["step_time_s"]["mean"] == pytest.approx(55.0)
    assert g["fwd_bwd_s"]["mean"] == pytest.approx(43.0)
    assert g["opt_s"]["mean"] == pytest.approx(0.5)
    assert g["phase_fraction"]["rollout_s"] == pytest.approx(11.0 / 55.0, abs=1e-4)
    assert g["phase_fraction"]["score_s"] == pytest.approx(0.5 / 55.0, abs=1e-4)
    assert g["phase_fraction"]["fwd_bwd_s"] == pytest.approx(43.0 / 55.0, abs=1e-4)
    assert g["phase_fraction"]["opt_s"] == pytest.approx(0.5 / 55.0, abs=1e-4)

    s = by_stage["sft"]
    assert s["step_time_s"]["mean"] == pytest.approx(8.0)

    md = (out / "summary.md").read_text()
    assert "None" not in md
    grpo_row = next(line for line in md.splitlines() if "| grpo |" in line)
    assert "| 55.0 |" in grpo_row
    assert "| 20% | 1% | 78% | 1% |" in grpo_row


def test_profile_summary_emits_relative_paths_under_cwd(tmp_path, monkeypatch):
    ps = _script("profile_summary")
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "results" / "profile"
    (out / "nsys_sft").mkdir(parents=True)
    (out / "nsys_sft" / "showcase.nsys-rep").write_bytes(b"")
    (out / "torch_sft").mkdir(parents=True)
    (out / "torch_sft" / "trace.json").write_text("{}")

    assert ps.main(["--out", str(out), "--runs", str(tmp_path / "runs")]) == 0
    rep = json.loads((out / "summary.json").read_text())
    assert rep["nsys"]["nsys_sft"]["timeline"] == "results/profile/nsys_sft/showcase.nsys-rep"
    assert rep["torch_traces"]["torch_sft"] == "results/profile/torch_sft/trace.json"
    md = (out / "summary.md").read_text()
    assert str(tmp_path) not in md


def test_live_metrics_reads_extra_fields(tmp_path):
    lm = _script("live_metrics")
    stages, runs = tmp_path / "stages", tmp_path / "runs" / "r1"
    stages.mkdir()
    runs.mkdir(parents=True)
    with ShowcaseStepLogger(runs / "steps.jsonl") as log:
        log.log(4, "grpo", loss=0.25, step_time_s=55.1, parse_rate=0.98)
    out = tmp_path / "live.json"
    assert lm.main(["--stages", str(stages), "--runs", str(tmp_path / "runs"), "--out", str(out),
                    "--gpu-csv", str(tmp_path / "none.csv")]) == 0
    snap = json.loads(out.read_text())
    assert snap["latest"]["step_time_s"] == pytest.approx(55.1)
    assert snap["latest"]["parse_rate"] == pytest.approx(0.98)


# --------------------------------------------------------------------------- 2. full_run --nvtx / --profile


def test_full_run_profile_never_combines_nvtx_and_profile(monkeypatch):
    import yaml

    full_mod = _script("full_run")
    cfg = yaml.safe_load((ROOT / "configs/showcase/full.yaml").read_text())
    f = full_mod.Full(cfg, dry_run=True)
    cmds: list[list[str]] = []
    monkeypatch.setattr(f, "run", lambda cmd: (cmds.append(list(cmd)), 0)[1])

    assert f.profile() == 0
    assert cmds

    for cmd in cmds:
        assert not ("--nvtx" in cmd and "--profile" in cmd), f"overlapping --nvtx and --profile in {cmd}"

    nsys_sft = [c for c in cmds if "profile_nsys.sh" in " ".join(c) and "train_sft.py" in " ".join(c)]
    torch_sft = [c for c in cmds if "runs/showcase/profile_sft_torch" in c]
    torch_grpo = [c for c in cmds if "runs/showcase/profile_grpo_torch" in c]
    assert len(nsys_sft) == 1 and "--nvtx" in nsys_sft[0] and "--profile" not in nsys_sft[0]
    assert len(torch_sft) == 1 and "--profile" in torch_sft[0] and "--nvtx" not in torch_sft[0]
    assert len(torch_grpo) == 1 and "--profile" in torch_grpo[0] and "--nvtx" not in torch_grpo[0]


def test_profile_nsys_fallback_strips_nvtx():
    sh = (ROOT / "scripts/showcase/profile_nsys.sh").read_text()
    fallback = sh[sh.index("\nelse\n"):]
    assert '"--nvtx"' in fallback


def test_train_sft_disables_nvtx_when_profile_enabled(tmp_path, monkeypatch, capsys):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    sft_mod = _script("train_sft")
    data = tmp_path / "data"
    it = generate_skill1_item(0, "train_sft")
    from labpt.showcase.prompts import format_prompt

    row = dict(it, messages=format_prompt(it), reference=json.dumps(it["oracle_output"], separators=(",", ":")))
    write_jsonl(data / "protocol" / "train_sft.jsonl", [row, row])

    seen_nvtx: list[bool] = []

    @contextlib.contextmanager
    def spy_nvtx(_model, enabled):
        seen_nvtx.append(bool(enabled))
        yield

    monkeypatch.setattr(sft_mod, "nvtx_context", spy_nvtx)
    rc = sft_mod.main([
        "--tiny", "--data", str(data), "--skills", "protocol",
        "--out", str(tmp_path / "sft"), "--steps", "1", "--batch-size", "2",
        "--max-length", "128", "--nvtx", "--profile",
    ])
    assert rc == 0
    assert seen_nvtx == [False]
    assert "disabling --nvtx" in capsys.readouterr().err


# --------------------------------------------------------------------------- 3. demo_closed_loop round 2 gating


def _scenario_rows_with_positive_regret():
    from labpt.showcase.skill3_design import landscape_from_item

    design = None
    for seed in range(20):
        cand = generate_skill3_item(seed, "test_id")
        land = landscape_from_item(cand)
        best0 = max(land.evaluate_true(o["x"]) for o in cand["input"]["observations"])
        reg0 = (float(cand["hidden"]["f_star"]) - best0) / float(cand["hidden"]["span"])
        if reg0 > 0.15:
            design = cand
            break
    assert design is not None
    return {
        "design": design,
        "protocol": generate_skill1_item(0, "test_id"),
        "recovery": generate_skill2_item(0, "test_id"),
    }


def _incumbent_design_output(design_item):
    """Valid-schema Skill 3 output whose next_batch repeats the initial incumbent (no regret improvement)."""
    B = int(design_item["input"]["budget"]["batch_size"])
    best_obs = max(design_item["input"]["observations"], key=lambda o: float(o["y"]))
    pt = dict(best_obs["x"])
    return {
        "analysis": {
            "est_params": {k: 0.0 for k in design_item["input"]["model"]["param_names"]},
            "predicted_optimum": pt,
            "predicted_value": float(best_obs["y"]),
        },
        "next_batch": [dict(pt) for _ in range(B)],
    }


def test_closed_loop_round2_gates_on_protocol_and_recovery_qc():
    demo = _script("demo_closed_loop")
    rows = _scenario_rows_with_positive_regret()
    oracle_design = rows["design"]["oracle_output"]
    oracle_proto = rows["protocol"]["oracle_output"]
    oracle_rec = rows["recovery"]["oracle_output"]

    # Case 1: protocol fails (strict=False), recovery passes, design proposes oracle in R1 & R2.
    def bad_proto(skill, row):
        if skill == "design":
            return oracle_design
        if skill == "protocol":
            return "{}"
        return oracle_rec

    res_p = demo.run_scenario(0, rows, "bad_proto", bad_proto, seed=0)
    assert res_p["measurements_accepted"] is False
    assert res_p["regret_start"] > 0.1
    assert res_p["regret_after_round1"] == res_p["regret_start"]
    assert res_p["regret_final"] == res_p["regret_start"]
    assert res_p["design_round2"]["valid_schema"] is True
    assert res_p["design_round2"]["measurements_accepted"] is False
    assert res_p["design_round2"]["batch_best_regret"] == pytest.approx(0.0, abs=1e-4)

    # Case 2: protocol passes, recovery fails (strict=False), design proposes oracle in R1 & R2.
    def bad_rec(skill, row):
        if skill == "design":
            return oracle_design
        if skill == "protocol":
            return oracle_proto
        return "{}"

    res_r = demo.run_scenario(0, rows, "bad_rec", bad_rec, seed=0)
    assert res_r["measurements_accepted"] is False
    assert res_r["regret_after_round1"] == res_r["regret_start"]
    assert res_r["regret_final"] == res_r["regret_start"]
    assert res_r["design_round2"]["measurements_accepted"] is False


def test_closed_loop_round2_enforces_schema_and_batch_size():
    demo = _script("demo_closed_loop")
    rows = _scenario_rows_with_positive_regret()
    inc_out = _incumbent_design_output(rows["design"])
    oracle_design = rows["design"]["oracle_output"]
    oracle_proto = rows["protocol"]["oracle_output"]
    oracle_rec = rows["recovery"]["oracle_output"]

    def make_policy(r2_output):
        calls = {"design": 0}

        def pol(skill, row):
            if skill == "protocol":
                return oracle_proto
            if skill == "recovery":
                return oracle_rec
            calls["design"] += 1
            return inc_out if calls["design"] == 1 else r2_output

        return pol

    # Invalid schema: missing `analysis` (only `next_batch` with oracle points)
    bad_schema = {"next_batch": oracle_design["next_batch"]}
    res_s = demo.run_scenario(0, rows, "bad_schema", make_policy(bad_schema), seed=0)
    assert res_s["measurements_accepted"] is True
    assert res_s["design_round2"]["valid_schema"] is False
    assert res_s["design_round2"]["error"] is not None
    assert res_s["design_round2"]["n_feasible_points"] == 0
    assert res_s["design_round2"]["measurements_accepted"] is False
    assert res_s["regret_final"] == res_s["regret_after_round1"] == res_s["regret_start"]

    # Wrong batch size: too short and too long
    for bad_batch in (oracle_design["next_batch"][:1], oracle_design["next_batch"] + oracle_design["next_batch"][:1]):
        wrong_len = {**oracle_design, "next_batch": bad_batch}
        res_l = demo.run_scenario(0, rows, "wrong_len", make_policy(wrong_len), seed=0)
        assert res_l["measurements_accepted"] is True
        assert res_l["design_round2"]["valid_schema"] is False
        assert "expected" in (res_l["design_round2"]["error"] or "")
        assert res_l["design_round2"]["n_feasible_points"] == 0
        assert res_l["regret_final"] == res_l["regret_after_round1"] == res_l["regret_start"]

    # Valid schema + exact batch size + passing QC: Round 2 IS credited and lowers regret to 0.
    res_ok = demo.run_scenario(0, rows, "valid_r2", make_policy(oracle_design), seed=0)
    assert res_ok["measurements_accepted"] is True
    assert res_ok["design_round2"]["valid_schema"] is True
    assert res_ok["design_round2"]["error"] is None
    assert res_ok["design_round2"]["measurements_accepted"] is True
    assert res_ok["regret_after_round1"] == res_ok["regret_start"] > 0.1
    assert res_ok["regret_final"] == pytest.approx(0.0, abs=1e-4)


# --------------------------------------------------------------------------- 4. rollout engine & ROLLOUT_MAX_CONTEXT


def test_install_rollout_engine_restores_on_close_context_and_uninstall():
    pytest.importorskip("torch")
    import posttrain.grpo as g

    from labpt.showcase.gen_engine import install_rollout_engine, uninstall_rollout_engine

    orig = g.generate_rollouts
    try:
        # close() restores original and is idempotent
        eng = install_rollout_engine("hf")
        assert g.generate_rollouts is eng
        eng.close()
        assert g.generate_rollouts is orig
        eng.close()
        assert g.generate_rollouts is orig

        # context manager restores on normal exit
        with install_rollout_engine("hf") as cm_eng:
            assert g.generate_rollouts is cm_eng
        assert g.generate_rollouts is orig

        # context manager restores on exception
        with pytest.raises(RuntimeError, match="boom"):
            with install_rollout_engine("hf") as err_eng:
                assert g.generate_rollouts is err_eng
                raise RuntimeError("boom")
        assert g.generate_rollouts is orig

        # uninstall_rollout_engine() restores active engine
        eng2 = install_rollout_engine("hf")
        assert g.generate_rollouts is eng2
        uninstall_rollout_engine()
        assert g.generate_rollouts is orig

        # out-of-order close of nested installs still restores orig
        e1 = install_rollout_engine("hf")
        e2 = install_rollout_engine("hf")
        assert g.generate_rollouts is e2
        e1.close()
        assert g.generate_rollouts is e2
        e2.close()
        assert g.generate_rollouts is orig
    finally:
        g.generate_rollouts = orig


def test_train_grpo_main_restores_rollout_engine_and_max_context(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import posttrain.grpo as g
    import posttrain.rl_common as rl_common

    from labpt.showcase.prompts import format_prompt

    train_grpo_cli = _script("train_grpo")
    data = tmp_path / "data"
    it = generate_skill1_item(0, "train_grpo")
    row = dict(it, messages=format_prompt(it), reference=json.dumps(it["oracle_output"], separators=(",", ":")))
    write_jsonl(data / "protocol" / "train_grpo.jsonl", [row, row])

    orig_gen = g.generate_rollouts
    orig_ctx = rl_common.ROLLOUT_MAX_CONTEXT

    # Normal run restores both globals
    rc = train_grpo_cli.main([
        "--tiny", "--tiny-context", "256", "--data", str(data), "--skills", "protocol",
        "--out", str(tmp_path / "grpo_ok"), "--steps", "1", "--prompts-per-step", "1",
        "--group-size", "2", "--max-new-tokens", "8", "--micro-batch-size", "2",
        "--engine", "hf", "--rollout-max-context", "12345",
    ])
    assert rc == 0
    assert g.generate_rollouts is orig_gen
    assert rl_common.ROLLOUT_MAX_CONTEXT == orig_ctx

    # Early failure (empty keep_ids -> SystemExit after installing engine and mutating ROLLOUT_MAX_CONTEXT)
    empty_ids = tmp_path / "empty_ids.json"
    empty_ids.write_text("[]")
    with pytest.raises(SystemExit, match="no GRPO prompts selected"):
        train_grpo_cli.main([
            "--tiny", "--tiny-context", "256", "--data", str(data), "--skills", "protocol",
            "--keep-ids", str(empty_ids), "--out", str(tmp_path / "grpo_err"),
            "--steps", "1", "--engine", "hf", "--rollout-max-context", "23456",
        ])
    assert g.generate_rollouts is orig_gen
    assert rl_common.ROLLOUT_MAX_CONTEXT == orig_ctx


# --------------------------------------------------------------------------- 5. minor fixes & doc hygiene


def test_sft_telemetry_logs_scheduled_lr(tmp_path):
    pytest.importorskip("torch")
    from posttrain.metrics import StepRecord
    from posttrain.sft import _scheduled_lr

    from labpt.showcase.training import SFTTelemetry

    class DummyTok:
        def encode(self, text, add_special_tokens=False):
            return list(range(max(1, len(text.split()))))

    examples = [{"prompt": "a b", "completion": "c d"}] * 4
    tel = SFTTelemetry(
        tmp_path / "steps.jsonl", examples, DummyTok(),
        batch_size=2, seed=0, max_length=64, lr=1e-4,
        steps=10, warmup_ratio=0.2, lr_schedule="cosine",
    )
    for s in (0, 1, 5, 9):
        tel.add(StepRecord(step=s, method="sft", loss=1.0, grad_norm=0.5))
    tel.out.close()

    lrs = [r["extra"]["lr"] for r in tel.out.records]
    expected = [_scheduled_lr(s, 10, 1e-4, "cosine", 0.2, 0.1) for s in (0, 1, 5, 9)]
    assert lrs == pytest.approx(expected)
    assert lrs[0] < lrs[1] and lrs[1] > lrs[2] > lrs[3]


def test_peak_mem_gb_scales_for_platform(monkeypatch):
    import resource

    import labpt.showcase.training as tr

    fake_usage = types.SimpleNamespace(ru_maxrss=2_000_000_000)  # 2 GB in bytes on macOS
    monkeypatch.setattr(resource, "getrusage", lambda _: fake_usage)
    monkeypatch.setattr(tr, "cuda_peak_mem_gb", lambda: None)

    monkeypatch.setattr(tr.sys, "platform", "darwin")
    assert tr.peak_mem_gb()["cpu_rss_peak_gb"] == pytest.approx(2.0)

    fake_usage_linux = types.SimpleNamespace(ru_maxrss=2_000_000)  # 2 GB in KiB on Linux
    monkeypatch.setattr(resource, "getrusage", lambda _: fake_usage_linux)
    monkeypatch.setattr(tr.sys, "platform", "linux")
    assert tr.peak_mem_gb()["cpu_rss_peak_gb"] == pytest.approx(2.0)


def test_grpo_telemetry_binds_generate_rollouts_kwargs(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import posttrain.grpo as g
    from posttrain.tiny import build_tiny_lm

    from labpt.showcase.training import GRPOTelemetry, RewardRecorder

    model, tok = build_tiny_lm(seed=0, n_layer=2, n_embd=64, n_positions=64)
    tel = GRPOTelemetry(tmp_path / "steps.jsonl", RewardRecorder(), group_size=2, max_new_tokens=6)
    try:
        with tel.patch_trainer():
            rows = g.generate_rollouts(
                model=model, tokenizer=tok, prompts=["hello world"], metas=[{}],
                group_size=2, max_new=6, temperature=1.0, seed=0,
            )
        assert len(rows) == 2
        assert tel.gen_tokens > 0
        assert len(tel.prompt_cut) == 1
    finally:
        tel.out.close()


def test_readme_closed_loop_table_columns_and_sanitized_profile_summary():
    readme = (ROOT / "docs/showcase/README.md").read_text().splitlines()
    hdr_idx = next(i for i, line in enumerate(readme) if "design r1 reward / strict" in line)
    header_cols = [c.strip() for c in readme[hdr_idx].strip().strip("|").split("|")]
    sep_cols = [c.strip() for c in readme[hdr_idx + 1].strip().strip("|").split("|")]
    data_cols = [c.strip() for c in readme[hdr_idx + 2].strip().strip("|").split("|")]
    assert header_cols[0] == "Scenario"
    assert len(header_cols) == len(sep_cols) == len(data_cols) == 7

    prof_md = (ROOT / "results/showcase/final/profile_summary.md").read_text()
    assert "/home/ubuntu/" not in prof_md
    assert "results/showcase/profile/nsys_grpo/showcase.nsys-rep" in prof_md


def test_load_model_passes_dtype_without_torch_dtype_deprecation(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from posttrain.tiny import build_tiny_lm

    from labpt.showcase.evaluation import load_model

    model, tok = build_tiny_lm(seed=0, n_layer=1, n_embd=32, n_positions=32)
    ckpt = tmp_path / "tiny_ckpt"
    model.save_pretrained(ckpt)
    tok.save_pretrained(ckpt)

    loaded, loaded_tok = load_model(str(ckpt), device="cpu", dtype="float32")
    assert loaded_tok.pad_token_id is not None
    assert str(next(loaded.parameters()).dtype) == "torch.float32"
