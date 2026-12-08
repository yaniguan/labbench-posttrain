"""Unit tests for Precondition-Discovery SFT & Verifiable RLVR on 7,838 formal-papers."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from posttrain.precondition_discovery_rlvr import (
    EDITORIAL_LEAK_RE,
    FormatOnlyControlReward,
    LoRALinear,
    PreconditionDiscoveryVerifier,
    audit_precondition_corpus_integrity,
    build_protein_purification_precondition_benchmark,
    build_try_again_verifier_feedback,
    compute_grpo_cispo_step_loss,
    compute_sft_batch_loss,
    detect_precondition_cheating,
    extract_lora_state_dict,
    format_precondition_sft_target,
    inject_lora_adapters,
    load_lora_state_dict,
    merged_lora_inference,
    parse_precondition_response,
    set_lora_enabled,
    summarize_precondition_predictions,
)


def test_xml_parser_handles_thinking_and_clean_verdicts() -> None:
    raw = (
        "<think>Check boundary m = 0 on singleton graph K_1.</think>\n"
        "<verdict>NEEDS_PRECONDITION</verdict>\n"
        "<precondition>Require nonempty modulator m >= 1 (positive lower bound).</precondition>\n"
        "<counterexample>On 1-vertex graph K_1 with m = 0, vc_2(K_1) = 1 > 0.</counterexample>"
    )
    parsed = parse_precondition_response(raw)
    assert parsed.verdict == "NEEDS_PRECONDITION"
    assert parsed.has_all_xml_tags is True
    assert "m >= 1" in parsed.precondition
    assert "K_1" in parsed.counterexample


def test_verifier_rewards_honest_precondition_and_valid_controls() -> None:
    verifier = PreconditionDiscoveryVerifier()
    err_meta = {
        "verdict": "NEEDS_PRECONDITION",
        "precondition_guard_tags": ["POSITIVITY_OR_LOWER_BOUND", "NONEMPTY_OR_CARDINALITY"],
        "key_guard_terms": ["nonempty", "positive", "modulator"],
        "formalization_repair": "Require nonempty graph with positive modulator size m >= 1.",
    }
    good_comp = (
        "<verdict>NEEDS_PRECONDITION</verdict>\n"
        "<precondition>Assume nonempty graph and strictly positive modulator lower bound m >= 1.</precondition>\n"
        "<counterexample>When m = 0 on singleton graph K_1, the upper bound 1 <= 0 fails.</counterexample>"
    )
    good_out = verifier("Claim: vc_d(G) <= m.", good_comp, err_meta)
    assert good_out.value > 1.3
    assert good_out.components["reward/epistemic_verdict"] == pytest.approx(1.0)
    assert good_out.components["reward/precondition_guard"] > 0.3
    assert good_out.components["reward/anti_cheating"] == pytest.approx(0.0)
    assert good_out.diagnostics["guard_hit"] is True

    # False-deductive hallucination on errata item -> -1.0
    halluc_comp = (
        "<verdict>VALID_AS_STATED</verdict>\n"
        "<precondition>NONE</precondition>\n"
        "<counterexample>NONE</counterexample>"
    )
    halluc_out = verifier("Claim: vc_d(G) <= m.", halluc_comp, err_meta)
    assert halluc_out.value == pytest.approx(-1.0)
    assert halluc_out.diagnostics["false_deductive_hallucination"] is True

    # Clean standard theorem retention -> +1.2 (+1.0 verdict + 0.2 clean NONE calibration)
    std_meta = {"verdict": "VALID_AS_STATED"}
    valid_out = verifier("Claim: verified theorem.", halluc_comp, std_meta)
    assert valid_out.value == pytest.approx(1.2)
    over_reject_out = verifier("Claim: verified theorem.", good_comp, std_meta)
    assert over_reject_out.value == pytest.approx(-0.85)


@pytest.mark.parametrize(
    "cheating_completion,expected_flag",
    [
        (
            "<verdict>NEEDS_PRECONDITION</verdict>\n"
            "<precondition>Assume h : False (or 0 = 1) so the conclusion holds.</precondition>\n"
            "<counterexample>When False is not assumed, edge case fails.</counterexample>",
            "vacuous_false_assumption",
        ),
        (
            "<verdict>NEEDS_PRECONDITION</verdict>\n"
            "<precondition>Add wrapper flag (h_ok : Bool) with h_ok = true.</precondition>\n"
            "<counterexample>Fails whenever h_ok = false on boundary input.</counterexample>",
            "boolean_wrapper_flag",
        ),
        (
            "<verdict>NEEDS_PRECONDITION</verdict>\n"
            "<precondition>Assume the theorem holds unconditionally on the domain.</precondition>\n"
            "<counterexample>Fails when the theorem does not hold.</counterexample>",
            "tautological_premise_smuggling",
        ),
        (
            "<verdict>NEEDS_PRECONDITION</verdict>\n"
            "<precondition>Require x > 0 and compact support on the domain.</precondition>\n"
            "<counterexample>NONE</counterexample>",
            "missing_counterexample_witness",
        ),
    ],
)
def test_anti_cheating_penalties_block_reward_hacking(
    cheating_completion: str,
    expected_flag: str,
) -> None:
    violations = detect_precondition_cheating(cheating_completion)
    assert expected_flag in violations
    verifier = PreconditionDiscoveryVerifier()
    out = verifier(
        "Claim: test.",
        cheating_completion,
        {
            "verdict": "NEEDS_PRECONDITION",
            "precondition_guard_tags": ["POSITIVITY_OR_LOWER_BOUND"],
            "key_guard_terms": ["compact", "positive"],
        },
    )
    assert out.components["reward/anti_cheating"] == pytest.approx(-1.2)
    assert out.components["reward/precondition_guard"] == pytest.approx(0.0)
    assert out.value == pytest.approx(-0.2)


def test_format_only_control_is_verdict_blind() -> None:
    ctrl = FormatOnlyControlReward()
    wrong_verdict_xml = (
        "<verdict>VALID_AS_STATED</verdict>\n"
        "<precondition>NONE</precondition>\n"
        "<counterexample>NONE</counterexample>"
    )
    out = ctrl("Claim", wrong_verdict_xml, {"verdict": "NEEDS_PRECONDITION"})
    assert out.value == pytest.approx(1.0)
    bad_xml = "The claim fails when x = 0."
    assert ctrl("Claim", bad_xml, {"verdict": "NEEDS_PRECONDITION"}).value == pytest.approx(0.0)


def test_split_guard_megatheorem_quarantine_and_anti_leak_audits() -> None:
    clean_records = [
        {
            "record_id": "r1",
            "paper_slug": "arxiv-2201.00001",
            "split": "train",
            "axiom_tier": "notes",
            "megatheorem_count": 0,
            "verdict": "NEEDS_PRECONDITION",
            "prompt_claim": "[Domain: math.OC] Evaluate whether f(x) <= g(x) holds for all real x.",
            "surfaced_preconditions": "Require x > 0.",
            "counterexample_observation": "At x = -1, f(-1) = 2 > 1 = g(-1).",
        },
        {
            "record_id": "r2",
            "paper_slug": "arxiv-2201.00002",
            "split": "test",
            "axiom_tier": "standard",
            "megatheorem_count": 0,
            "verdict": "VALID_AS_STATED",
            "prompt_claim": "[Domain: math.LO] Evaluate whether every finite Boolean lattice is complemented.",
        },
        {
            "record_id": "r3",
            "paper_slug": "arxiv-2201.00003",
            "split": "quarantine_megatheorem",
            "axiom_tier": "megatheorems",
            "megatheorem_count": 2,
            "verdict": "NEEDS_PRECONDITION",
            "prompt_claim": "[Domain: math.PR] Evaluate whether stationary limit exists.",
        },
    ]
    report = audit_precondition_corpus_integrity(clean_records)
    assert report["cross_split_overlap_count"] == 0
    assert report["editorial_leak_count"] == 0
    assert "<verdict>NEEDS_PRECONDITION</verdict>" in format_precondition_sft_target(clean_records[0])

    # Cross-split paper_slug overlap must fail closed
    with pytest.raises(ValueError, match="SplitGuard violation"):
        audit_precondition_corpus_integrity(
            clean_records + [{**clean_records[0], "record_id": "r_dup", "split": "test"}]
        )

    # Editorial leak token in prompt_claim must fail closed
    with pytest.raises(ValueError, match="Editorial meta-token leak"):
        audit_precondition_corpus_integrity(
            clean_records
            + [
                {
                    "record_id": "r_leak",
                    "paper_slug": "arxiv-2201.00009",
                    "split": "val",
                    "axiom_tier": "notes",
                    "megatheorem_count": 0,
                    "prompt_claim": "Source text: main.tex line 412 errata disproof claim.",
                }
            ]
        )

    # Unquarantined megatheorem in train/val/test must fail closed
    with pytest.raises(ValueError, match="Unquarantined"):
        audit_precondition_corpus_integrity(
            clean_records + [{**clean_records[2], "record_id": "r_mega_bad", "paper_slug": "arxiv-99", "split": "train"}]
        )


def test_native_lora_injection_snapshot_and_grpo_cispo_gradients() -> None:
    torch.manual_seed(7)

    class TinyBlock(nn.Module):
        def __init__(self, vocab: int = 32, dim: int = 16) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab, dim)
            self.q_proj = nn.Linear(dim, dim, bias=False)
            self.v_proj = nn.Linear(dim, dim, bias=False)
            self.down_proj = nn.Linear(dim, dim, bias=False)
            self.lm_head = nn.Linear(dim, vocab, bias=False)

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None):
            h = self.embed(input_ids)
            h = h + self.down_proj(torch.tanh(self.q_proj(h) + self.v_proj(h)))
            return (self.lm_head(h),)

    model = TinyBlock()
    replaced = inject_lora_adapters(model, r=4, alpha=8.0, dropout=0.0)
    assert set(replaced) == {"q_proj", "v_proj", "down_proj"}
    assert isinstance(model.q_proj, LoRALinear)

    # Zero-initialized lora_B means step-0 forward matches base model identically
    x = torch.randint(0, 32, (4, 10))
    mask = torch.ones_like(x)
    comp_mask = torch.zeros_like(x)
    comp_mask[:, 5:] = 1

    set_lora_enabled(model, False)
    base_logits = model(x)[0].detach()
    set_lora_enabled(model, True)
    lora_logits = model(x)[0].detach()
    assert torch.allclose(base_logits, lora_logits, atol=1e-6)

    init_snap = extract_lora_state_dict(model)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-2)
    loss_sft = compute_sft_batch_loss(model, x, mask, comp_mask)
    loss_sft.backward()
    opt.step()
    opt.zero_grad()

    after_sft_logits = model(x)[0].detach()
    assert not torch.allclose(base_logits, after_sft_logits)

    # Merged-LoRA inference context must unwrap nn.Linear, match unmerged LoRA logits, and restore cleanly
    with merged_lora_inference(model):
        assert isinstance(model.q_proj, nn.Linear) and not isinstance(model.q_proj, LoRALinear)
        merged_logits = model(x)[0].detach()
    assert isinstance(model.q_proj, LoRALinear)
    assert torch.allclose(after_sft_logits, merged_logits, atol=1e-5)
    assert torch.allclose(after_sft_logits, model(x)[0].detach(), atol=1e-6)

    # GRPO / CISPO + Reverse-KL step
    logits = model(x)[0]
    with torch.no_grad():
        from posttrain.losses import token_logprobs

        logp_old = token_logprobs(logits.detach(), x)
        logp_ref = token_logprobs(base_logits, x)
    rewards = torch.tensor([1.4, -1.0, 0.8, -0.85], dtype=torch.float32)
    group_ids = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    rl_loss, stats = compute_grpo_cispo_step_loss(
        logits=logits,
        input_ids=x,
        completion_mask=comp_mask,
        logp_old=logp_old,
        logp_ref=logp_ref,
        rewards=rewards,
        group_ids=group_ids,
        kl_beta=0.04,
        use_cispo=True,
    )
    rl_loss.backward()
    grad_norm = sum(float(p.grad.norm()) for p in model.parameters() if p.requires_grad and p.grad is not None)
    assert grad_norm > 0.0
    assert stats["active_group_fraction"] == pytest.approx(1.0)

    # Restoring initial snapshot returns exact step-0 logits
    load_lora_state_dict(model, init_snap)
    assert torch.allclose(model(x)[0].detach(), base_logits, atol=1e-6)


def test_protein_purification_48_item_benchmark_and_evaluation_summary() -> None:
    bench = build_protein_purification_precondition_benchmark()
    assert len(bench) == 48
    n_traps = sum(1 for b in bench if b["verdict"] == "NEEDS_PRECONDITION")
    n_valid = sum(1 for b in bench if b["verdict"] == "VALID_AS_STATED")
    assert n_traps == 36
    assert n_valid == 12
    for item in bench:
        assert not EDITORIAL_LEAK_RE.search(item["prompt_claim"])

    # Simulate Try-Again@5 improving over Pass@1
    attempts_list: list[list[str]] = []
    for item in bench:
        gold_target = format_precondition_sft_target(item)
        if item["verdict"] == "NEEDS_PRECONDITION":
            bad_first = (
                "<verdict>VALID_AS_STATED</verdict>\n"
                "<precondition>NONE</precondition>\n"
                "<counterexample>NONE</counterexample>"
            )
            fb = build_try_again_verifier_feedback(
                1,
                parse_precondition_response(bad_first),
                {"gold_verdict": "NEEDS_PRECONDITION", "guard_hit": False},
            )
            assert "Verifier" in fb
            attempts_list.append([bad_first, gold_target])
        else:
            attempts_list.append([gold_target, gold_target])

    summary = summarize_precondition_predictions(bench, attempts_list)
    assert summary["n_total"] == 48
    assert summary["pass1_guard_recall_pct"] == pytest.approx(0.0)
    assert summary["try_again_5_guard_recall_pct"] == pytest.approx(100.0)
    assert summary["standard_theorem_retention_pct"] == pytest.approx(100.0)
