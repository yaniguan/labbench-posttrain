"""LabDojo bridge: text episodes, replay-verified reward, tamper rejection, verified SFT data, CPU smoke.

Tests that need LabDojo skip unless it is importable (LABDOJO_ROOT=<checkout of the pinned commit>,
or `pip install -e '.[labdojo]'`). The import-safety tests always run.
"""
from __future__ import annotations

import copy
import json
import math

import pytest

from posttrain import labdojo_bridge as lb

needs_labdojo = pytest.mark.skipif(
    not lb.labdojo_available(),
    reason=f"LabDojo {lb.LABDOJO_VERSION} not found: set LABDOJO_ROOT to a checkout of {lb.LABDOJO_COMMIT} "
    f"or run {lb.LABDOJO_INSTALL}",
)


def test_bridge_imports_without_labdojo_and_reports_why(monkeypatch, tmp_path):
    monkeypatch.setenv("LABDOJO_ROOT", str(tmp_path))
    monkeypatch.setattr(lb, "_CACHE", {})
    status = lb.labdojo_status()
    assert status["available"] is False
    assert "not a LabDojo checkout" in status["reason"]
    assert status["pinned_commit"] == "840ac363757a082421c2ea2e1c584ecc3aaf1286"
    with pytest.raises(lb.LabDojoUnavailable):
        lb.shipped_tasks()


def test_parse_decision_is_strict():
    assert lb.parse_decision('{"submit": {"route": "A"}}') == {"submit": {"route": "A"}}
    assert lb.parse_decision('```json\n{"action": {"type": "inspect"}}\n```') == {"action": {"type": "inspect"}}
    for bad in ("", "route A", '{"submit": {}} trailing', '{"submit": {}, "action": {}}', '{"answer": 1}',
                '[{"submit": {}}]', '{"submit": NaN}'):
        assert lb.parse_decision(bad) is None, bad


def test_render_chat_matches_tiny_template_layout():
    msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "{}"}]
    assert lb.render_chat(msgs) == "user: hi\nassistant: {}\nassistant: "
    assert lb.render_chat(msgs, add_generation_prompt=False) == "user: hi\nassistant: {}\n"


@needs_labdojo
def test_shipped_tasks_are_enumerated_at_runtime():
    tasks = lb.shipped_tasks()
    assert "dispatch" in tasks
    ld = lb._load()
    assert set(tasks) <= {"dispatch", *ld.EXAMPLES}
    with pytest.raises(ValueError, match="unknown LabDojo task"):
        lb.LabDojoTextEpisode("not_a_task", 0)


@needs_labdojo
def test_training_seeds_exclude_eval_split():
    ld = lb._load()
    with pytest.raises(ValueError, match="dev or public"):
        lb.check_seed(ld.theta.EVAL_SEED_MIN)
    assert all(ld.theta.split_of(s) in ("dev", "public") for s in lb.training_seeds(5))


@needs_labdojo
def test_prompt_is_public_view_only():
    ep = lb.LabDojoTextEpisode("balance", 0)
    try:
        text = ep.prompt
        assert ep.view["instructions"].strip()[:40] in text
        assert lb.CONTRACT in text
        assert set(json.loads(text.split("\n\n")[-1].split("\n")[0])) == {"task", "parameters", "limits"}
    finally:
        ep.close()


@needs_labdojo
@pytest.mark.parametrize("task", ["dispatch", "balance"])
def test_verified_reward_scores_reference_one_and_garbage_zero(task):
    (row,) = lb.build_grpo_prompts([task], [0])
    gold = lb.canonical(lb.reference_episode(task, 0)["decisions"][-1])
    reward = lb.LabDojoVerifiedReward()
    assert reward(row["prompt"], gold, row).value == 1.0
    bad = reward(row["prompt"], "the answer is A", row)
    assert bad.value == 0.0 and bad.diagnostics["parsed"] is False and bad.diagnostics["verified"] is True
    wrong = reward(row["prompt"], '{"submit": {}}', row)
    assert wrong.value == 0.0 and wrong.diagnostics["status"] == "submitted"
    assert reward.counts["verified"] == 3 and reward.counts["passed"] == 1 and reward.counts["rejected"] == 0


@needs_labdojo
def test_tampered_records_score_zero_and_are_counted():
    from labdojo.evalkit.task import digest as labdojo_digest

    ep = lb.reference_episode("balance", 0)
    spec, record = ep["spec"], ep["record"]
    reward = lb.LabDojoVerifiedReward()
    assert reward.score_record(record, spec)["reward"] == 1

    outcome = copy.deepcopy(record)
    outcome["report"]["strict_pass"] = not outcome["report"]["strict_pass"]
    action = copy.deepcopy(record)
    action["training"]["turns"][-1]["decision"] = {"submit": {"offset_mg": 7}}
    # An attacker who also recomputes the digest is still caught by replay.
    resealed = copy.deepcopy(action)
    del resealed["sha256"]
    resealed["sha256"] = labdojo_digest(resealed)
    other_seed = lb._load().EpisodeSpec("balance", 1, lang="en", max_turns=spec.max_turns)

    for bad, s in ((outcome, spec), (action, spec), (resealed, spec), (record, other_seed), ({"report": {}}, spec)):
        assert reward.score_record(bad, s) is None
    assert reward.counts["rejected"] == 5
    assert reward.counts["verified"] == 1
    assert sum(reward.counts["reasons"].values()) == 5


@needs_labdojo
def test_prompt_mismatch_is_rejected():
    (row,) = lb.build_grpo_prompts(["balance"], [0])
    reward = lb.LabDojoVerifiedReward()
    out = reward(row["prompt"].replace("100", "101", 1), '{"submit": {"offset_mg": 0}}', row)
    assert out.value == 0.0 and out.diagnostics["reason"] == "prompt_mismatch"
    forged = {**row, "prefix_json": "[]"}
    assert reward(row["prompt"], '{"submit": {"offset_mg": 0}}', forged).value == 0.0
    assert reward.counts["prompt_mismatch"] == 2


@needs_labdojo
def test_trl_reward_func_columns():
    rows = lb.build_grpo_prompts(["dispatch"], [0, 1])
    gold = [lb.canonical(lb.reference_episode("dispatch", r["seed"])["decisions"][-1]) for r in rows]
    fn = lb.LabDojoVerifiedReward().trl_reward_func()
    cols = {k: [r[k] for r in rows] for k in ("labdojo_task", "seed", "prefix_json", "max_turns", "prompt_sha256")}
    completions = [[{"role": "assistant", "content": gold[0]}], "nope"]
    assert fn(prompts=[r["messages"] for r in rows], completions=completions, **cols) == [1.0, 0.0]


@needs_labdojo
def test_demonstrations_manifest_rows_and_reverification(tmp_path):
    out = tmp_path / "demos"
    manifest = lb.generate_demonstrations(out, tasks=["dispatch", "balance"], seeds=[0, 1], dispatch_teacher_scenarios=4)
    rows = lb.load_sft_rows(out / "sft.jsonl")
    t = manifest["totals"]
    assert t["episodes"] == 4 and t["verified"] == 4 and t["passed"] == 4 and t["rejected"] == 0
    assert t["sft_rows"] == len(rows) == sum(c["rows"] for c in manifest["per_task"].values()) + manifest["dispatch_teachers"]["rows"]
    assert manifest["dispatch_teachers"]["rows"] > 0
    assert manifest["labdojo"]["version"] == lb.LABDOJO_VERSION
    for r in rows:
        assert set(r) >= {"task", "prompt", "answer"} and r["task"].startswith("labdojo_")
        assert r["prompt"][0]["role"] == "user" and r["prompt"][-1]["role"] == "user"
        assert lb.parse_decision(r["answer"]) is not None
    ex = lb.to_posttrain_examples(rows)
    assert ex[0]["prompt"].endswith("assistant: ") and ex[0]["completion"] == rows[0]["answer"]

    check = lb.verify_demonstrations(out)
    assert check["records"] == 4 and check["rows_total"] == len(rows)

    edited = rows[0] | {"answer": '{"submit": {"route": "A"}}'}
    (out / "sft.jsonl").write_text("".join(lb.canonical(r) + "\n" for r in [edited, *rows[1:]]), encoding="utf-8")
    with pytest.raises(ValueError, match="differs from the manifest"):
        lb.verify_demonstrations(out)


@needs_labdojo
def test_labrl_registry_env():
    from labrl.envs import make_verifiable_env

    env = make_verifiable_env("labdojo", tasks=["balance"], seeds=[0])
    (row,) = env.prompts()
    gold = lb.canonical(lb.reference_episode("balance", 0)["decisions"][-1])
    assert env.score_observable(row, gold).scalar == 1.0
    pkt = env.score_observable(row, "junk")
    assert pkt.scalar == 0.0 and pkt.parsed is False


@needs_labdojo
def test_cpu_sft_and_grpo_steps_on_tiny_model(tmp_path):
    pytest.importorskip("torch")
    from posttrain.batching import clone_frozen
    from posttrain.grpo import train_grpo
    from posttrain.sft import train_sft
    from posttrain.tiny import build_tiny_lm

    lb.generate_demonstrations(tmp_path, tasks=["balance"], seeds=[0, 1])
    examples = lb.to_posttrain_examples(lb.load_sft_rows(tmp_path / "sft.jsonl"))
    model, tok = build_tiny_lm(seed=0, n_positions=2048)
    sft = train_sft(examples, steps=2, batch_size=2, seed=0, max_length=2048, model=model, tokenizer=tok)
    assert all(math.isfinite(x) for x in sft["losses"])

    reward = lb.LabDojoVerifiedReward()
    prompts = lb.build_grpo_prompts(["balance"], [0, 1])
    out = train_grpo(prompts, reward, model=sft["model"], tokenizer=tok, reference=clone_frozen(sft["model"]),
                     sft_anchor=clone_frozen(sft["model"]), steps=2, group_size=2, max_new_tokens=8, seed=0)
    assert out["status"] == "ran" and out["reference_unchanged"] is True
    assert reward.counts["calls"] == 8 and reward.counts["verified"] == 8 and reward.counts["rejected"] == 0
