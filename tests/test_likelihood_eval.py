"""Format-free option-likelihood eval (#81): loaders, scoring modes, refuse handling, reporting."""
from __future__ import annotations

import json

import pytest
import torch

from labeval.data import REFUSE, load
from labeval.likelihood import (
    COMMITTED_GENERATIVE_LABBENCH_MACRO,
    MODES,
    NULL_PROMPT,
    HFLogLikelihoodScorer,
    OptionItem,
    bioprobench_pqa_option_items,
    check_kill_criterion,
    compare_arms,
    generative_gap,
    labbench_option_items,
    main,
    score_items,
    summarize,
)


class TableScorer:
    """Scores continuations with a user function of (context, continuation)."""

    def __init__(self, fn):
        self.fn = fn
        self.calls = 0

    def loglikelihood(self, requests):
        self.calls += len(requests)
        return [(float(self.fn(c, x)), max(1, len(x.split()))) for c, x in requests]


def _item(gold=1, refuse=3, n=4, prompt="gen prompt"):
    opts = [f"option {i}" for i in range(n)]
    if refuse is not None:
        opts[refuse] = REFUSE
    return OptionItem(
        id=f"q{gold}{n}", benchmark="labbench", family="ProtocolQA", question="Which step?",
        options=opts, gold=gold, refuse=refuse, generative_prompt=prompt, letters=list("ABCD"[:n]),
    )


def test_labbench_option_items_match_generative_order():
    items = labbench_option_items(("ProtocolQA", "CloningScenarios"), seed=0)
    assert len(items) == 141
    assert {it.family for it in items} == {"ProtocolQA", "CloningScenarios"}
    gen = {it.id: it for it in load(seed=0, families=["ProtocolQA", "CloningScenarios"])}
    for it in items:
        g = gen[it.id]
        assert it.letters[it.gold] == g.answer
        assert it.letters[it.refuse] == g.unsure
        assert it.options[it.refuse] == REFUSE
        assert not it.options[0].startswith("(A)")
        assert g.choices[it.gold].endswith(it.options[it.gold])
        assert "[ANSWER]" in it.generative_prompt


def test_bioprobench_pqa_items_have_gold_and_no_refuse():
    items = bioprobench_pqa_option_items(split="test", limit=50)
    assert len(items) == 50
    for it in items:
        assert it.refuse is None
        assert 0 <= it.gold < len(it.options)
    assert items[0].options[items[0].gold] == "0.3"


def test_gold_preferring_scorer_is_correct_in_every_mode():
    it = _item()

    def fn(ctx, cont):
        if ctx.endswith("[ANSWER]"):
            return 0.0 if cont == "B" else -3.0
        if ctx == NULL_PROMPT:
            return -1.0
        return 0.0 if cont == " option 1" else -4.0

    rows = score_items([it], TableScorer(fn))
    assert set(rows[0]["correct"]) == set(MODES)
    for mode in ("sum", "mean", "calibrated", "constrained_letter"):
        assert rows[0]["correct"][mode], mode
    # choices-only sees the same scores here, so it also picks the gold
    assert rows[0]["pred"]["choices_only_mean"] == 1


def test_refuse_is_excluded_from_likelihood_modes_but_logged():
    it = _item(gold=1, refuse=3)

    def fn(ctx, cont):
        if cont.strip() == REFUSE:
            return 5.0
        return 0.0 if cont == " option 1" else -2.0

    row = score_items([it], TableScorer(fn), modes=("sum",))[0]
    assert row["pred"]["sum"] == 1
    assert row["refuse_would_win"]["sum"] is True
    summ = summarize([row])
    assert summ["labbench"]["modes"]["sum"]["refuse_win_rate"] == 1.0


def test_calibration_removes_option_prior():
    it = _item(gold=2, refuse=None)
    # Option 0 is a priori likely (high under the null prompt); the question lifts option 2 the most.
    prior = {" option 0": -1.0, " option 1": -6.0, " option 2": -5.0, " option 3": -6.0}
    lift = {" option 0": 0.0, " option 1": 0.0, " option 2": 3.0, " option 3": 0.0}

    def fn(ctx, cont):
        if ctx == NULL_PROMPT:
            return prior[cont]
        return prior[cont] + lift[cont]

    row = score_items([it], TableScorer(fn), modes=("sum", "calibrated"))[0]
    assert row["pred"]["sum"] == 0
    assert row["pred"]["calibrated"] == 2


def test_mean_mode_normalizes_length():
    it = OptionItem(id="x", benchmark="labbench", family="ProtocolQA", question="q",
                    options=["a b c d e f", "z"], gold=0, refuse=None)

    def fn(ctx, cont):
        return -1.0 * len(cont.split())   # -1 per token for both options

    row = score_items([it], TableScorer(fn), modes=("sum", "mean"))[0]
    assert row["pred"]["sum"] == 1       # shorter option wins the raw sum
    assert row["pred"]["mean"] == 0      # tie per token resolves to the lowest index


def test_constrained_letter_skipped_without_generative_prompt():
    it = _item(prompt=None)
    row = score_items([it], TableScorer(lambda c, x: 0.0), modes=("mean", "constrained_letter"))[0]
    assert "constrained_letter" not in row["pred"]


def test_unknown_mode_rejected():
    with pytest.raises(ValueError):
        score_items([_item()], TableScorer(lambda c, x: 0.0), modes=("bogus",))


def test_summary_gap_compare_and_kill():
    good = []
    bad = []
    for i in range(20):
        base = {"id": f"q{i}", "benchmark": "labbench", "family": "ProtocolQA" if i % 2 else "CloningScenarios",
                "n_options": 4, "gold": 0, "refuse": 3}
        good.append({**base, "pred": {"mean": 0}, "correct": {"mean": True, "constrained_letter": True}})
        bad.append({**base, "pred": {"mean": 1}, "correct": {"mean": i < 5, "constrained_letter": False}})
    s_good = summarize(good)
    assert s_good["labbench"]["modes"]["mean"]["pooled"]["mean"] == 1.0
    assert s_good["labbench"]["modes"]["mean"]["family_macro"] == 1.0
    gap = generative_gap(s_good, arm="base")
    assert gap["generative_macro"] == COMMITTED_GENERATIVE_LABBENCH_MACRO["base"] == 0.0046
    assert gap["generative_minus_likelihood"] == pytest.approx(0.0046 - 1.0)
    cmp = compare_arms(good, bad, mode="mean")
    assert cmp["n_paired"] == 20
    assert cmp["paired_bootstrap"]["diff"] == pytest.approx(0.75)
    assert cmp["mcnemar"]["n10"] == 15 and cmp["mcnemar"]["n01"] == 0
    # base likelihood 0.25 on ProtocolQA (below 0.332) and constrained letter 0.0 (near 0.0046) -> kill
    k = check_kill_criterion(summarize(bad))
    assert k["status"] == "computed" and k["kill"] is True
    assert check_kill_criterion(s_good)["kill"] is False
    assert generative_gap({}, arm="base")["status"] == "not run"


def test_hf_scorer_matches_manual_logprob_and_is_padding_invariant():
    from posttrain.tiny import build_tiny_lm

    model, tok = build_tiny_lm(seed=0, n_positions=128)
    scorer = HFLogLikelihoodScorer(model, tok, batch_size=4)
    reqs = [("Question: a\n\nAnswer:", " yes"), ("Q:", " a much longer continuation here"), ("x", " z")]
    batched = scorer.loglikelihood(reqs)
    single = [HFLogLikelihoodScorer(model, tok, batch_size=1).loglikelihood([r])[0] for r in reqs]
    for (a, na), (b, nb) in zip(batched, single):
        assert na == nb
        assert a == pytest.approx(b, abs=1e-4)
    ctx, cont = reqs[0]
    ids = tok.encode(ctx, add_special_tokens=False) + tok.encode(cont, add_special_tokens=False)
    n_cont = len(tok.encode(cont, add_special_tokens=False))
    with torch.no_grad():
        logp = torch.log_softmax(model(input_ids=torch.tensor([ids])).logits[0, :-1], dim=-1)
    manual = sum(float(logp[t - 1, ids[t]]) for t in range(len(ids) - n_cont, len(ids)))
    assert batched[0][0] == pytest.approx(manual, abs=1e-4)
    assert batched[0][1] == n_cont


def test_cli_tiny_smoke_writes_rows(tmp_path):
    report = main([
        "--model", "tiny", "--name", "t", "--benchmarks", "labbench", "--limit-per-subset", "2",
        "--arm", "base", "--n-boot", "50", "--output-dir", str(tmp_path),
    ])
    out = json.loads((tmp_path / "likelihood_t.json").read_text(encoding="utf-8"))
    assert len(out["rows"]) == 4
    assert out["meta"]["eval_only"] is True
    assert report["generative_gap"]["status"] == "computed"
    assert "kill_check" in report
    cmp = main(["compare", str(tmp_path / "likelihood_t.json"), str(tmp_path / "likelihood_t.json"), "--n-boot", "20"])
    assert cmp["paired_bootstrap"]["diff"] == 0.0


def test_option_prefix_and_context_wrapper_are_applied():
    seen = []

    def fn(ctx, cont):
        seen.append((ctx, cont))
        return 0.0

    score_items([_item()], TableScorer(fn), modes=("calibrated",), context_fn=lambda s: "<chat>" + s,
                option_prefix="")
    assert all(ctx.startswith("<chat>") for ctx, _ in seen)
    assert ("<chat>" + NULL_PROMPT, "option 0") in seen
