"""Mixed-policy GRPO groups with verified off-policy traces (#79)."""
from __future__ import annotations

import ast
import json

import pytest
import torch

from bioenvs import make_env
from posttrain.batching import clone_frozen, snapshot_state, states_equal
from posttrain.mixed_policy import (
    LUFFY_GAMMA,
    gold_traces,
    group_advantages,
    load_teacher_traces,
    mixed_policy_loss,
    policy_shaping,
    train_mixed_policy,
    zero_variance_fraction,
)


def _env(task="pqa", split="train", n=6, **kw):
    env = make_env(task, split=split, seed=0, **kw)
    env.rows = env.rows[:n]
    return env


def test_policy_shaping_value_and_gradient():
    p = torch.tensor([0.01, 0.1, 0.5, 0.9])
    assert torch.allclose(policy_shaping(p), p / (p + LUFFY_GAMMA))
    logp = torch.log(p).clone().requires_grad_(True)
    policy_shaping(torch.exp(logp)).sum().backward()
    expect = p * LUFFY_GAMMA / (p + LUFFY_GAMMA) ** 2
    assert torch.allclose(logp.grad, expect, atol=1e-6)


def test_group_advantages_and_zero_variance():
    adv = group_advantages([1, 0, 0, 0.5, 0.5, 0.5], [0, 0, 0, 1, 1, 1])
    assert adv[:3].sum().abs() < 1e-5 and adv[0] > 0
    assert torch.all(adv[3:] == 0)
    assert zero_variance_fraction([1, 0, 0, 0.5, 0.5, 0.5], [0, 0, 0, 1, 1, 1]) == 0.5
    assert zero_variance_fraction([], []) == 0.0


def test_off_policy_rows_ignore_old_logprobs_and_clipping():
    logp = torch.log(torch.tensor([[0.2, 0.3], [0.2, 0.3]])).requires_grad_(True)
    ref = logp.detach().clone()
    mask = torch.ones(2, 2)
    adv = torch.tensor([1.0, 1.0])
    off = torch.tensor([False, True])
    # old logprobs far below the current ones -> on-policy ratio is clipped, off-policy unaffected
    old_a = logp.detach() - 2.0
    old_b = logp.detach() - 5.0
    la, _ = mixed_policy_loss(logp, old_a, ref, adv, mask, off, kl_coef=0.0)
    lb, _ = mixed_policy_loss(logp, old_b, ref, adv, mask, off, kl_coef=0.0)
    assert la.item() == pytest.approx(lb.item())
    la.backward()
    g = logp.grad
    assert torch.all(g[0] == 0)            # clipped on-policy row has no gradient
    assert torch.all(g[1] < 0)             # off-policy row: loss falls as logp rises (positive advantage)


def test_kl_anchor_is_kept_on_all_tokens():
    logp = torch.log(torch.tensor([[0.5], [0.5]]))
    ref = torch.log(torch.tensor([[0.1], [0.1]]))
    mask = torch.ones(2, 1)
    zero_adv = torch.zeros(2)
    off = torch.tensor([False, True])
    loss, stats = mixed_policy_loss(logp, logp, ref, zero_adv, mask, off, kl_coef=0.01)
    assert stats["kl"] > 0
    assert loss.item() == pytest.approx(0.01 * stats["kl"], rel=1e-5)


def test_gold_traces_score_one_and_are_train_only():
    for task in ("pqa", "ord", "err"):
        env = _env(task)
        traces = gold_traces(env)
        assert len(traces) == len(env)
        for i in range(len(env)):
            s = env.sample(i)
            assert env.score(s, traces[s.id]).value == 1.0
    with pytest.raises(ValueError):
        gold_traces(_env("pqa", split="test"))


def test_teacher_traces_are_checker_filtered(tmp_path):
    env = _env("pqa")
    s0, s1 = env.sample(0), env.sample(1)
    choices = s1.info["choices"]
    choices = ast.literal_eval(choices) if isinstance(choices, str) else choices
    wrong = next(c for c in choices if c != s1.info["answer"])
    path = tmp_path / "teacher.jsonl"
    path.write_text(
        "\n".join([
            json.dumps({"id": s0.id, "completion": f"[ANSWER_START]{s0.info['answer']} & 100[ANSWER_END]"}),
            json.dumps({"id": s1.id, "completion": f"[ANSWER_START]{wrong} & 100[ANSWER_END]"}),
            json.dumps({"id": "TEST-PQA-000000", "completion": "[ANSWER_START]0.3 & 100[ANSWER_END]"}),
        ]) + "\n",
        encoding="utf-8",
    )
    traces = load_teacher_traces(path, env)
    assert set(traces) == {s0.id}


def test_train_mixed_policy_tiny_injects_one_trace_per_group():
    from posttrain.tiny import build_tiny_lm

    model, tok = build_tiny_lm(seed=0, n_positions=1024)
    ref = clone_frozen(model)
    before = snapshot_state(ref)
    envs = {"pqa": _env("pqa"), "ord": _env("ord")}
    traces = {t: gold_traces(e) for t, e in envs.items()}
    out = train_mixed_policy(
        envs, model=model, tokenizer=tok, reference=ref, traces=traces, steps=1, prompts_per_step=2,
        group_size=3, max_new_tokens=4, lr=1e-3, seed=0,
    )
    h = out["history"][0]
    assert h["n_off_policy_rows"] == 2
    assert h["zero_variance_mixed"] <= h["zero_variance_on_policy"]
    assert 0.0 < h["off_policy_token_frac"] < 1.0
    assert states_equal(before, snapshot_state(ref))


def test_on_policy_arm_and_bad_config():
    from posttrain.tiny import build_tiny_lm

    model, tok = build_tiny_lm(seed=1, n_positions=1024)
    envs = {"pqa": _env("pqa", reward_mode="format")}
    out = train_mixed_policy(envs, model=model, tokenizer=tok, n_off_policy=0, steps=1, prompts_per_step=1,
                             group_size=2, max_new_tokens=4, seed=0)
    assert out["history"][0]["n_off_policy_rows"] == 0
    with pytest.raises(ValueError):
        train_mixed_policy(envs, model=model, tokenizer=tok, n_off_policy=2, group_size=2, steps=1)
    with pytest.raises(ValueError):
        train_mixed_policy({"pqa": _env("pqa", split="test")}, model=model, tokenizer=tok, steps=1)
