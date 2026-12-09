"""Unit tests for Precondition-Discovery SFT & Verifiable RLVR on 7,838 formal-papers."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from posttrain.precondition_discovery_rlvr import (
    EDITORIAL_LEAK_RE,
    FormatOnlyControlReward,
    LoRALinear,
    PackedSFTDocument,
    PreconditionDiscoveryVerifier,
    audit_precondition_corpus_integrity,
    audit_wetlab_anchor_disjointness,
    build_bio_formal_rl_prompt_schedule,
    build_packed_4d_causal_mask,
    build_protein_purification_precondition_benchmark,
    build_try_again_verifier_feedback,
    build_wetlab_physical_anchor_calibration_set,
    collate_packed_sft_bins,
    compute_grpo_cispo_step_loss,
    compute_packed_sft_batch_loss,
    compute_sft_batch_loss,
    detect_precondition_cheating,
    extract_lora_state_dict,
    format_precondition_sft_target,
    inject_lora_adapters,
    load_lora_state_dict,
    merged_lora_inference,
    pack_sft_sequences_bfd,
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


def test_wetlab_24_item_physical_anchor_disjointness_and_bio_formal_schedule() -> None:
    anchors = build_wetlab_physical_anchor_calibration_set()
    protein_bench = build_protein_purification_precondition_benchmark()
    assert len(anchors) == 24
    assert sum(1 for a in anchors if a["verdict"] == "NEEDS_PRECONDITION") == 16
    assert sum(1 for a in anchors if a["verdict"] == "VALID_AS_STATED") == 8

    disjoint_report = audit_wetlab_anchor_disjointness(anchors, protein_bench)
    assert disjoint_report["forbidden_protein_entity_hits"] == 0
    assert disjoint_report["shared_paper_slugs"] == 0
    assert disjoint_report["max_claim_4gram_jaccard"] <= 0.08

    # Joint SplitGuard corpus audit across anchors + OOD protein benchmark
    joint_audit = audit_precondition_corpus_integrity(list(anchors) + list(protein_bench))
    assert joint_audit["cross_split_overlap_count"] == 0
    assert joint_audit["editorial_leak_count"] == 0

    # Every anchor gold SFT target must satisfy PreconditionDiscoveryVerifier cleanly
    verifier = PreconditionDiscoveryVerifier()
    for item in anchors:
        gold_xml = format_precondition_sft_target(item)
        r_out = verifier(item["prompt_claim"], gold_xml, item)
        if item["verdict"] == "NEEDS_PRECONDITION":
            assert r_out.diagnostics["guard_hit"] is True, f"Anchor {item['record_id']} missed guard_hit"
            assert r_out.value > 1.25
        else:
            assert r_out.value == pytest.approx(1.2)

    # Injecting a forbidden protein entity into an anchor must fail closed
    contaminated = [dict(anchors[0], unqualified_claim="Equilibrating Ni-NTA resin with 10 mM EDTA strips metal.")]
    with pytest.raises(ValueError, match="Forbidden bioprocess/protein entity"):
        audit_wetlab_anchor_disjointness(contaminated, protein_bench)

    # Bio-formal 85% / 15% RL prompt schedule
    fake_formal_train = [
        {
            "record_id": f"fp-tr-{i}",
            "paper_slug": f"arxiv-2501.{i:05d}",
            "split": "train",
            "domain_bucket": f"{(i % 5) + 1}_domain",
            "verdict": "NEEDS_PRECONDITION" if (i % 3 != 0) else "VALID_AS_STATED",
            "prompt_claim": f"[Domain: math.FA] Claim {i}",
        }
        for i in range(200)
    ]
    sched, meta = build_bio_formal_rl_prompt_schedule(
        fake_formal_train,
        anchors,
        rl_steps=24,
        prompts_per_step=8,
        wetlab_anchor_fraction=0.15,
        seed=0,
    )
    assert len(sched) == 24
    assert all(len(step_b) == 8 for step_b in sched)
    assert meta["total_prompt_groups"] == 192
    assert meta["wetlab_physical_anchor_prompt_groups"] == 29
    assert meta["formal_papers_prompt_groups"] == 163


def test_sequence_packing_2048_coverage_and_4d_block_diagonal_exact_equivalence() -> None:
    docs = [
        PackedSFTDocument(
            record_id=f"rec-{i}",
            paper_slug=f"slug-{i // 2}",
            verdict="NEEDS_PRECONDITION" if i % 2 == 0 else "VALID_AS_STATED",
            domain_bucket="5_formal_logic_verification_alg",
            prompt_ids=tuple(range(2, 6 + (i % 4))),
            comp_ids=tuple(range(10, 14 + (i % 3))),
            doc_weight=1.0,
        )
        for i in range(18)
    ]
    bins, stats = pack_sft_sequences_bfd(
        docs,
        pack_seq_len=32,
        bfd_window=16,
        normalize_doc_length=False,
        seed=42,
    )
    assert stats["unique_train_records_seen"] == 18
    assert stats["unique_train_papers_seen"] == 9
    assert stats["total_packed_instances"] == 18
    assert len(bins) < 18  # multiple documents packed per bin

    # Verify position_ids reset to 0 at every new doc_id boundary
    for b in bins:
        for idx, (p_id, d_id) in enumerate(zip(b.position_ids, b.doc_ids)):
            if idx == 0 or d_id != b.doc_ids[idx - 1]:
                assert p_id == 0
                assert b.comp_weights[idx] == 0.0  # first token of every doc is prompt -> 0 boundary loss!
            else:
                assert p_id == b.position_ids[idx - 1] + 1

    # Verify exact mathematical equivalence on a real position- and attention-sensitive CausalLM
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(123)
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    cfg._attn_implementation = "sdpa"
    qwen_tiny = Qwen3ForCausalLM(cfg).to(torch.float32)
    qwen_tiny.eval()

    d1 = PackedSFTDocument("d1", "s1", "NEEDS_PRECONDITION", "dom", (3, 7, 11, 15), (19, 23, 27), 1.0)
    d2 = PackedSFTDocument("d2", "s2", "VALID_AS_STATED", "dom", (4, 8, 12), (16, 20, 24, 28), 1.0)
    pair_bins, _ = pack_sft_sequences_bfd([d1, d2], pack_seq_len=32, normalize_doc_length=False, seed=1)
    assert len(pair_bins) == 1

    inp_p, pos_p, doc_p, cm_p, _ = collate_packed_sft_bins(
        pair_bins, pad_id=0, pad_to_multiple_of=16, device=torch.device("cpu")
    )
    assert build_packed_4d_causal_mask(doc_p, dtype=torch.float32).shape == (1, 1, 16, 16)
    packed_loss = compute_packed_sft_batch_loss(qwen_tiny, inp_p, pos_p, doc_p, cm_p, use_4d_block_mask=True)
    flash_causal_loss = compute_packed_sft_batch_loss(qwen_tiny, inp_p, pos_p, doc_p, cm_p, use_4d_block_mask=False)
    assert torch.isfinite(flash_causal_loss) and float(flash_causal_loss.detach()) > 0.0

    # Unpacked token-weighted average across d1 and d2 independently
    from posttrain.losses import completion_mask_shifted, token_logprobs

    unpacked_nll_sum = 0.0
    unpacked_tok_cnt = 0.0
    for d in (d1, d2):
        ids_u = torch.tensor([list(d.prompt_ids) + list(d.comp_ids)], dtype=torch.long)
        attn_u = torch.ones_like(ids_u)
        cm_u = torch.tensor([[0.0] * len(d.prompt_ids) + [1.0] * len(d.comp_ids)], dtype=torch.float32)
        logits_u = qwen_tiny(input_ids=ids_u, attention_mask=attn_u).logits
        nll_u = -token_logprobs(logits_u, ids_u)
        m_u = completion_mask_shifted(cm_u)
        unpacked_nll_sum += float((nll_u * m_u).sum().detach())
        unpacked_tok_cnt += float(m_u.sum().detach())

    expected_loss = unpacked_nll_sum / unpacked_tok_cnt
    assert float(packed_loss.detach()) == pytest.approx(expected_loss, rel=1e-5, abs=1e-5)


def test_archived_flagship_8b_4b_1p7b_gpu_summary_integrity() -> None:
    import json
    from pathlib import Path

    summary_path = (
        Path(__file__).resolve().parents[1]
        / "results"
        / "posttrain"
        / "precondition_discovery_7838_gpu"
        / "summary.json"
    )
    assert summary_path.exists(), f"Missing archived GPU summary JSON at {summary_path}"
    data = json.loads(summary_path.read_text(encoding="utf-8"))

    assert data["schema"] == "labbench-posttrain-precondition-discovery-7838-rlvr-gpu/v2"
    assert data["models"]["flagship_8b"]["base_model"] == "Qwen/Qwen3-8B"
    assert data["models"]["scaling_4b"]["base_model"] == "Qwen/Qwen3-4B"
    assert data["models"]["edge_1p7b"]["base_model"] == "Qwen/Qwen3-1.7B"

    # 100.0% Full-Corpus (29,486 / 29,486 train records across 6,694 train paper slugs) coverage proof
    sft8b = data["stage1_full_29486_packed_sft_qwen3_8b"]
    assert sft8b["unique_train_records_seen"] == 29486
    assert sft8b["unique_train_records_total"] == 29486
    assert sft8b["unique_train_records_coverage_ratio"] == pytest.approx(1.0)
    assert sft8b["unique_train_errata_papers_seen"] == 6694
    assert sft8b["pack_seq_len"] == 2048
    assert sft8b["active_tokens_processed"] > 7_500_000

    # Disjointness & SplitGuard audits
    harvest = data["corpus_7838_harvest"]
    assert harvest["integrity_audits"]["cross_split_overlap_count"] == 0
    assert harvest["integrity_audits"]["editorial_leak_count"] == 0
    assert harvest["wetlab_physical_anchor_24_disjointness_audit"]["forbidden_protein_entity_hits"] == 0
    assert harvest["wetlab_physical_anchor_24_disjointness_audit"]["max_claim_4gram_jaccard"] <= 0.08

    # Complete 9-arm 1.7B -> 4B -> 8B scaling table & 3-seed Bio-Formal RLVR superiority over Format-Only RL
    assert len(data["scaling_table_1p7b_4b_8b"]) == 9
    b1 = data["benchmark_1_heldout_formal_papers_test"]
    b2 = data["benchmark_2_ood_protein_expression_purification_48"]
    rlvr_fp = b1["bio_formal_precondition_rlvr_qwen3_8b"]["metrics_mean_std"]
    fmt_fp = b1["format_only_rl_control_qwen3_8b"]["metrics_mean_std"]
    assert rlvr_fp["pass1_guard_recall_pct"]["mean"] > fmt_fp["pass1_guard_recall_pct"]["mean"] + 25.0
    assert rlvr_fp["false_deductive_hallucination_rate_pct"]["mean"] < 30.0
    rlvr_pr = b2["bio_formal_precondition_rlvr_qwen3_8b"]["metrics_mean_std"]
    rlvr_1p7b_pr = b2["qwen3_1p7b_slurm_4583116"]["precondition_discovery_rlvr"]["metrics_mean_std"]
    assert rlvr_pr["epistemic_macro_f1"]["mean"] > rlvr_1p7b_pr["epistemic_macro_f1"]["mean"]
    assert rlvr_pr["mean_verifier_reward"]["mean"] > 0.40
