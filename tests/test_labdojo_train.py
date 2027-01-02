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
import torch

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


@pytest.mark.parametrize("version, key", [("4.40.0", "torch_dtype"), ("4.55.4", "torch_dtype"),
                                          ("4.56.0", "dtype"), ("4.57.1", "dtype"), ("5.0.0", "dtype")])
def test_dtype_kwargs_matches_transformers_version(version, key):
    assert lt.dtype_kwargs(torch.bfloat16, version) == {key: torch.bfloat16}


@pytest.mark.parametrize("version, key", [("4.55.4", "torch_dtype"), ("4.56.0", "dtype")])
def test_load_policy_passes_the_dtype_keyword_the_installed_transformers_accepts(monkeypatch, version, key):
    import transformers
    from posttrain.tiny import build_tiny_lm

    model, tok = build_tiny_lm(seed=0)
    seen = {}

    def fake_model(name, **kwargs):
        seen.update(kwargs)
        return model

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", fake_model)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda name, **kw: tok)
    # Resolving the Auto classes can replace the lazy `transformers` entry in sys.modules; patch the live one.
    monkeypatch.setattr(sys.modules["transformers"], "__version__", version)
    lt.load_policy("some/model", tiny=False, lora=False, lora_r=8, lora_alpha=16, device="cpu",
                   dtype="bfloat16", seed=0)
    assert seen == {key: torch.bfloat16}


def test_generate_turn_keeps_the_kv_cache_on_under_gradient_checkpointing():
    from posttrain.tiny import build_tiny_lm

    model, tok = build_tiny_lm(seed=0)
    getattr(model, "activation_checkpointing_enable", model.gradient_checkpointing_enable)()
    seen = {}
    generate = model.generate

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return generate(*args, **kwargs)

    model.generate = spy
    out = lt.generate_turn(model, tok, tok.encode("ab"), max_new_tokens=3, sample=False, temperature=1.0, top_p=1.0)
    assert seen["use_cache"] is True
    assert 0 < len(out) <= 3


def _perturb(model):
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.add_(0.1)


def test_reference_weights_use_swaps_once_and_restores():
    from posttrain.tiny import build_tiny_lm

    model, _ = build_tiny_lm(seed=0)
    frozen = model.transformer.wpe.weight
    frozen.requires_grad_(False)
    frozen_before = frozen.detach().clone()
    ref = lt.ReferenceWeights(model)
    assert "transformer.wpe.weight" not in ref.ref
    _perturb(model)
    trained = {n: p.detach().clone() for n, p in model.named_parameters()}
    prompt, completion = [5, 6, 7], [8, 9]
    with ref.use(model) as m:
        assert m is model
        for n, p in model.named_parameters():
            if n in ref.ref:
                assert torch.equal(p, ref.ref[n])
        in_ctx = lt.completion_logprobs(model, prompt, completion)
    for n, p in model.named_parameters():
        assert torch.equal(p, trained[n])
    assert torch.equal(frozen, frozen_before)
    # Backward-compatible per-call API gives the same reference log-probs and also restores.
    assert torch.allclose(ref.logprobs(model, prompt, completion), in_ctx)
    for n, p in model.named_parameters():
        assert torch.equal(p, trained[n])
    assert not torch.allclose(lt.completion_logprobs(model, prompt, completion), in_ctx)


def test_reference_weights_use_restores_on_error():
    from posttrain.tiny import build_tiny_lm

    model, _ = build_tiny_lm(seed=0)
    ref = lt.ReferenceWeights(model)
    _perturb(model)
    trained = {n: p.detach().clone() for n, p in model.named_parameters()}
    with pytest.raises(RuntimeError):
        with ref.use(model):
            raise RuntimeError("boom")
    for n, p in model.named_parameters():
        assert torch.equal(p, trained[n])


def test_phase_profiler_traces_one_step_with_trace_steps_0_0(tmp_path):
    prof = lt.PhaseProfiler(tmp_path, "grpo", trace_steps=(0, 0))
    prof.start()
    assert prof.prof is not None
    prof.end(1)
    assert prof.prof is None and (tmp_path / "profile" / "grpo" / "trace.json").is_file()
    prof.start()
    assert prof.prof is None
    prof.end(1)
    prof.close()


def test_entry_point_traces_a_single_grpo_step():
    text = SCRIPT.read_text()
    assert 'PhaseProfiler(out, "grpo", trace_steps=(0, 0), trace=first_seed' in text
    assert "slice_tokens=args.grpo_trace_tokens or None" in text


def test_phase_profiler_slice_stops_trace_after_token_limit(tmp_path):
    prof = lt.PhaseProfiler(tmp_path, "grpo", trace_steps=(0, 0), slice_tokens=3)
    prof.start()
    prof.note_generated_tokens(1)
    prof.note_generated_tokens(1)
    assert prof.prof is not None
    prof.note_generated_tokens(1)
    assert prof.prof is None and prof.slice_stopped
    assert (tmp_path / "profile" / "grpo" / "trace.json").is_file()
    prof.note_generated_tokens(5)
    prof.end(1)
    prof.start()
    assert prof.prof is None
    prof.end(1)
    prof.close()


def test_phase_profiler_trace_disabled_writes_timing_only(tmp_path):
    prof = lt.PhaseProfiler(tmp_path, "grpo", trace_steps=(0, 0), trace=False)
    prof.start()
    assert prof.prof is None
    prof.end(1)
    summary = prof.close()
    d = tmp_path / "profile" / "grpo"
    assert (d / "steps.jsonl").is_file() and summary["steps"] == 1
    assert not (d / "trace.json").exists()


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


def test_classify_episode_failure_covers_colorimeter_and_queue_modes():
    assert lt.classify_episode_failure(lt.Rollout("queue", 0, verified=True, strict_pass=True, status="submitted")) == "pass"
    assert lt.classify_episode_failure(lt.Rollout("queue", 0, verified=False, strict_pass=False)) == "replay_rejected"
    assert lt.classify_episode_failure(lt.Rollout("colorimeter", 0, verified=True, status="truncated", parse_failures=2)) == "parse_failure"
    assert lt.classify_episode_failure(lt.Rollout("colorimeter", 0, verified=True, status="truncated", parse_failures=0)) == "missing_submission"
    assert lt.classify_episode_failure(
        lt.Rollout("colorimeter", 0, verified=True, status="submitted", report={"details": {"evidence_complete": False}})
    ) == "missing_steps_or_evidence"
    assert lt.classify_episode_failure(
        lt.Rollout("colorimeter", 0, verified=True, status="submitted", report={"details": {"evidence_complete": True, "absolute_error_mM": 0.02}})
    ) == "wrong_computed_value"
    assert lt.classify_episode_failure(
        lt.Rollout("queue", 0, verified=True, status="submitted", report={"details": {"inspected_first": False}})
    ) == "wrong_action_order"
    assert lt.classify_episode_failure(
        lt.Rollout("queue", 0, verified=True, status="submitted", report={"details": {"inspected_first": True, "complete": False}})
    ) == "missing_steps"
    assert lt.classify_episode_failure(
        lt.Rollout("queue", 0, verified=True, status="submitted", report={"details": {"inspected_first": True, "complete": True, "calibration": False}})
    ) == "wrong_calibration"
    assert lt.classify_episode_failure(
        lt.Rollout("queue", 0, verified=True, status="submitted", report={"details": {"inspected_first": True, "complete": True, "calibration": True, "on_time": False}})
    ) == "missed_deadline_or_order"
    assert lt.classify_episode_failure(
        lt.Rollout("queue", 0, verified=True, status="submitted", report={"details": {"inspected_first": True, "complete": True, "calibration": True, "on_time": True, "answer": False}})
    ) == "wrong_computed_value"


def test_save_eval_artifacts_writes_transcripts_and_sealed_records(tmp_path):
    ro = lt.Rollout(
        task="colorimeter",
        seed=2000,
        turns=[lt.Turn([1, 2], [3, 4], '{"submit":{"concentration_mM":0.05}}', True, False)],
        record={"sha256": "abc", "report": {"details": {"evidence_complete": True, "absolute_error_mM": 0.017}}},
        reward=0.0,
        score=0.0,
        verified=True,
        strict_pass=False,
        status="submitted",
        report={"details": {"evidence_complete": True, "absolute_error_mM": 0.017}},
        messages=[{"role": "user", "content": "read"}, {"role": "assistant", "content": '{"submit":{"concentration_mM":0.05}}'}],
    )
    paths = lt.save_eval_artifacts(tmp_path, "heldout_after_sft", [ro])
    ep_rows = [json.loads(line) for line in (tmp_path / paths["episodes_jsonl"]).read_text(encoding="utf-8").splitlines()]
    rec_rows = [json.loads(line) for line in (tmp_path / paths["records_jsonl"]).read_text(encoding="utf-8").splitlines()]
    assert len(ep_rows) == 1 and ep_rows[0]["failure_mode"] == "wrong_computed_value"
    assert ep_rows[0]["messages"][0]["role"] == "user" and ep_rows[0]["report"]["details"]["absolute_error_mM"] == 0.017
    assert len(rec_rows) == 1 and rec_rows[0]["record"]["sha256"] == "abc"


def test_parse_task_demo_seeds_supports_ranges_and_lists():
    assert lt.parse_task_demo_seeds(["colorimeter=0:4", "queue=0,4,5,7"]) == {
        "colorimeter": [0, 1, 2, 3],
        "queue": [0, 4, 5, 7],
    }
    with pytest.raises(ValueError, match="invalid"):
        lt.parse_task_demo_seeds(["colorimeter"])


def test_render_chat_honors_enable_thinking_flag():
    seen = {}

    class FakeTok:
        chat_template = "{% if enable_thinking %}<think>{% endif %}"

        def apply_chat_template(self, messages, **kwargs):
            seen.update(kwargs)
            return "rendered"

    lt.render_chat(FakeTok(), [{"role": "user", "content": "hi"}], enable_thinking=False)
    assert seen["enable_thinking"] is False
    lt.render_chat(FakeTok(), [{"role": "user", "content": "hi"}], enable_thinking=True)
    assert seen["enable_thinking"] is True


def test_grpo_dynamic_sampling_skip_zero_var_and_group_logging(tmp_path, monkeypatch):
    from posttrain.tiny import build_tiny_lm

    model, tok = build_tiny_lm(seed=0)
    calls = []

    def fake_rollout(model, tokenizer, task, seed, scorer, **kw):
        calls.append((task, seed))
        # Seed 100 always returns 1.0 (zero variance); seed 101 alternates 1.0 and 0.0 (nonzero variance)
        if seed == 100:
            r = 1.0
        else:
            idx = sum(1 for _, s in calls if s == seed)
            r = 1.0 if idx % 2 == 1 else 0.0
        return lt.Rollout(
            task=task,
            seed=seed,
            turns=[lt.Turn([5, 6, 7], [8, 9], "{}", True, False)],
            reward=r,
            score=r,
            verified=True,
            strict_pass=bool(r == 1.0),
            status="submitted",
            generated_tokens=2,
            prompt_tokens=3,
        )

    monkeypatch.setattr(lt, "rollout_episode", fake_rollout)

    # 1. Dynamic resampling replaces zero-variance seed 100 with informative seed 101
    prof1 = lt.PhaseProfiler(tmp_path / "r1", "grpo", trace=False)
    res1 = lt.train_grpo_stage(
        model, tok, [("queue", 100), ("queue", 101)],
        steps=1, group_size=2, prompts_per_step=1, lr=1e-4, kl_beta=0.01,
        temperature=1.0, top_p=1.0, max_turns=4, max_new_tokens=8, max_context=64,
        seed=0, prof=prof1, reward_mode="graded", dynamic_sampling_max_rounds=2,
        skip_zero_variance_steps=True,
    )
    prof1.close()
    assert res1["totals"]["updates"] == 1
    assert res1["totals"]["active_pg_steps"] == 1
    assert res1["totals"]["skipped_zero_variance_steps"] == 0
    g0 = res1["history"][0]["groups"][0]
    assert set(g0) >= {"task", "seed", "rewards", "scores", "strict_passes", "zero_variance", "resample_round"}
    assert g0["zero_variance"] is False

    # 2. When only zero-variance seed 100 is available and skip_zero_variance_steps=True, optimizer update is skipped
    prof2 = lt.PhaseProfiler(tmp_path / "r2", "grpo", trace=False)
    res2 = lt.train_grpo_stage(
        model, tok, [("queue", 100)],
        steps=1, group_size=2, prompts_per_step=1, lr=1e-4, kl_beta=0.01,
        temperature=1.0, top_p=1.0, max_turns=4, max_new_tokens=8, max_context=64,
        seed=0, prof=prof2, reward_mode="graded", dynamic_sampling_max_rounds=0,
        skip_zero_variance_steps=True,
    )
    prof2.close()
    assert res2["totals"]["updates"] == 0
    assert res2["totals"]["skipped_zero_variance_steps"] == 1
    assert res2["history"][0]["updated"] is False
    assert res2["history"][0]["groups"][0]["rewards"] == [1.0, 1.0]


@needs_labdojo
def test_split_seeds_enforces_disjoint_demo_and_grpo_seeds():
    ok = lt.split_seeds([100, 101], [2000, 2001], demo_seeds=[0, 1, 2, 3], tasks=["queue", "colorimeter"])
    assert ok["demo_grpo_overlap_count"] == 0
    with pytest.raises(ValueError, match="overlap SFT demonstration seeds"):
        lt.split_seeds([0, 1], [2000], demo_seeds=[0, 1, 2, 3], tasks=["queue"])
    allowed = lt.split_seeds([0, 1], [2000], demo_seeds=[0, 1, 2, 3], tasks=["queue"], allow_demo_grpo_overlap=True)
    assert allowed["demo_grpo_overlap_count"] == 2


@needs_labdojo
def test_queue_and_colorimeter_seed_coverage_diagnostic():
    # Old 4-seed demo pool [0, 1, 2, 3] has 100% spurious calibration-order correlation on queue (2/4 quadrants)
    # and misses the middle concentration range on colorimeter (#105).
    cov4 = lt.inspect_task_seed_coverage({"queue": [0, 1, 2, 3], "colorimeter": [0, 1, 2, 3]})
    assert cov4["queue"]["quadrants_covered"] == 2
    assert cov4["queue"]["all_4_quadrants_covered"] is False
    assert cov4["colorimeter"]["bins"]["mid_0.055_0.095"] == 0
    assert cov4["colorimeter"]["covers_all_3_bins"] is False

    # Expanded 8-seed demo pool [0..7] covers all 4 queue quadrants and all 3 colorimeter concentration bins.
    cov8 = lt.inspect_task_seed_coverage({"queue": list(range(8)), "colorimeter": list(range(8))})
    assert cov8["queue"]["quadrants_covered"] == 4
    assert cov8["queue"]["all_4_quadrants_covered"] is True
    assert cov8["colorimeter"]["covers_all_3_bins"] is True


@needs_labdojo
def test_task_seeds_override_and_reverification(tmp_path):
    out = tmp_path / "demos"
    manifest = lb.generate_demonstrations(
        out,
        tasks=["balance", "queue", "colorimeter"],
        seeds=[0, 1],
        task_seeds={"queue": [0, 1, 4, 7], "colorimeter": [0, 1, 4, 5, 6]},
    )
    assert manifest["per_task"]["balance"]["episodes"] == 2
    assert manifest["per_task"]["queue"]["episodes"] == 4
    assert manifest["per_task"]["colorimeter"]["episodes"] == 5
    check = lb.verify_demonstrations(out)
    assert check["records"] == 11
