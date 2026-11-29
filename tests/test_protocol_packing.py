"""Unit and differential equivalence tests for `posttrain/protocol_packing.py`.

Verifies:
  1. Step-boundary-aware prompt truncation preserves intact step lines and `[ANSWER_START]` tags.
  2. Deterministic Best-Fit Decreasing (`OBFD`) bin-packing invariants and padding waste reduction.
  3. Exact `0.0` cross-protocol attention leakage under 4D additive block-diagonal causal masks
     (vs positive leakage under `naive_concat_unmasked`) on both GPT-2 and Qwen3 architectures.
  4. Exact forward-logit and backward-gradient equivalence between 4D packed execution
     (`protocol_pack_tok_norm` and `protocol_pack_seq_norm`, including multi-bin micro-batches)
     and standalone single-sequence execution (`batch_size=1`) on GPT-2 and Qwen3.
  5. Exact DPO pair log-prob, loss, and backward-gradient equivalence for `protocol_pack_dpo`
     against unpacked single-pair DPO (`average_logprobs=False` and `True`).
  6. End-to-end SFT and DPO execution across all 5 batching/packing modes under both Iso-Epoch
     and Iso-Wall-Clock budgets.
"""
from __future__ import annotations

import copy

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel, Qwen3Config, Qwen3ForCausalLM

from posttrain.batching import collate, encode_example, forward_logprobs, sequence_logprob
from posttrain.losses import dpo_loss, sft_nll, token_logprobs
from posttrain.protocol_packing import (
    DPO_PACKING_MODES,
    PACKING_MODES,
    build_dpo_step_batches,
    build_step_batches,
    build_step_batches_from_encoded,
    count_example_completion_tokens,
    cross_protocol_attention_leakage,
    encode_protocol_example,
    evaluate_completion_nll,
    forward_model_batch,
    obfd_pack_sequences,
    packed_dpo_pair_logprobs,
    packed_sft_loss,
    train_dpo_packed,
    train_sft_packed,
)
from posttrain.tiny import build_tiny_lm


def _build_tiny_qwen3(seed: int = 0, vocab_size: int = 128) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        bos_token_id=1,
        eos_token_id=1,
        pad_token_id=0,
        attention_dropout=0.0,
    )
    return Qwen3ForCausalLM(cfg)


def _build_tiny_gpt2(seed: int = 0, vocab_size: int = 128, n_positions: int = 256) -> GPT2LMHeadModel:
    torch.manual_seed(seed)
    cfg = GPT2Config(
        vocab_size=vocab_size,
        n_positions=n_positions,
        n_embd=32,
        n_layer=2,
        n_head=2,
        bos_token_id=1,
        eos_token_id=1,
        pad_token_id=0,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
    )
    return GPT2LMHeadModel(cfg)


def test_step_boundary_truncation_preserves_steps_and_footer():
    _, tok = build_tiny_lm(seed=0, n_positions=512)
    header = "Order the protocol steps:\n"
    steps = [f"[{i}] Incubate tube {i} at {20 + i} C for 10 min.\n" for i in range(12)]
    footer = "Output wrapped between [ANSWER_START] and [ANSWER_END].\n"
    prompt = header + "".join(steps) + footer
    completion = "[ANSWER_START][0, 1, 2][ANSWER_END]"

    ids, cm = encode_protocol_example(
        tok, prompt, completion, max_length=180, step_boundary_truncate=True
    )
    assert len(ids) <= 180
    assert len(ids) == len(cm)
    prompt_len = cm.index(1)
    decoded_prompt = tok.decode(ids[:prompt_len], skip_special_tokens=False)
    # Footer instruction and opening header are kept intact on line boundaries.
    assert "[ANSWER_START]" in decoded_prompt
    assert "Order the protocol steps:" in decoded_prompt
    for line in decoded_prompt.splitlines():
        if line.startswith("["):
            assert line.endswith("10 min.")


def test_obfd_packing_invariants_and_waste_reduction():
    _, tok = build_tiny_lm(seed=0, n_positions=512)
    examples = [
        {"prompt": "PQA short 1?", "completion": " [ANSWER_START]A & 90[ANSWER_END]"},
        {"prompt": "GEN long 1: " + ("Step detail. " * 14), "completion": " 1. Mix.\n2. Heat 37 C.\n3. Spin."},
        {"prompt": "PQA short 2?", "completion": " [ANSWER_START]B & 80[ANSWER_END]"},
        {"prompt": "ERR med 1: " + ("Context line. " * 6), "completion": " [ANSWER_START]True[ANSWER_END]"},
        {"prompt": "ORD long 2: " + ("Shuffle step. " * 10), "completion": " [ANSWER_START][2, 0, 1][ANSWER_END]"},
        {"prompt": "PQA short 3?", "completion": " [ANSWER_START]C & 95[ANSWER_END]"},
    ]
    encoded = [
        (i, *encode_protocol_example(tok, r["prompt"], r["completion"], max_length=256))
        for i, r in enumerate(examples)
    ]
    bins = obfd_pack_sequences(encoded, pack_seq_len=280)
    seen_indices = sorted(seg.orig_idx for b in bins for seg in b.segments)
    assert seen_indices == list(range(len(examples)))
    assert all(b.used_tokens <= 280 for b in bins)

    _, global_stats, _, _ = build_step_batches(
        tok, examples, mode="naive_global_pad", max_seq_len=256, pack_seq_len=280, micro_batch_size=3
    )
    _, dyn_stats, _, _ = build_step_batches(
        tok, examples, mode="naive_dynamic_pad", max_seq_len=256, pack_seq_len=280, micro_batch_size=3
    )
    _, pack_stats, _, _ = build_step_batches(
        tok, examples, mode="protocol_pack_seq_norm", max_seq_len=256, pack_seq_len=280, max_bins_per_micro_batch=4
    )
    assert pack_stats.pad_waste_pct < dyn_stats.pad_waste_pct < global_stats.pad_waste_pct
    assert pack_stats.mean_protocols_per_bin > 1.5


@pytest.mark.parametrize("arch", ["gpt2", "qwen3"])
def test_4d_mask_zero_cross_protocol_attention_leakage_and_perturbation_invariance(arch: str):
    _, tok = build_tiny_lm(seed=0, n_positions=256)
    vocab_n = len(tok)
    model = _build_tiny_gpt2(seed=7, vocab_size=vocab_n) if arch == "gpt2" else _build_tiny_qwen3(seed=7, vocab_size=vocab_n)
    model = model.double()
    model.config._attn_implementation = "eager"
    model.eval()

    ex_a1 = {"prompt": "Protocol Alpha:", "completion": " heat 37 C"}
    ex_a2 = {"prompt": "Completely different first item!!", "completion": " centrifuge 9000 rpm"}
    ex_b = {"prompt": "Protocol Beta:", "completion": " wash with PBS"}

    enc_1 = [
        (0, *encode_protocol_example(tok, ex_a1["prompt"], ex_a1["completion"], 96)),
        (1, *encode_protocol_example(tok, ex_b["prompt"], ex_b["completion"], 96)),
    ]
    enc_2 = [
        (0, *encode_protocol_example(tok, ex_a2["prompt"], ex_a2["completion"], 96)),
        (1, *encode_protocol_example(tok, ex_b["prompt"], ex_b["completion"], 96)),
    ]

    # 1. Protocol-packed 4D block-diagonal mask -> exact 0.0 leakage & invariant Beta logits.
    b_pack_1, _, _, _ = build_step_batches_from_encoded(
        tok, enc_1, mode="protocol_pack_tok_norm", pack_seq_len=160, mask_dtype=torch.float64
    )
    b_pack_2, _, _, _ = build_step_batches_from_encoded(
        tok, enc_2, mode="protocol_pack_tok_norm", pack_seq_len=160, mask_dtype=torch.float64
    )
    out_p1 = forward_model_batch(model, b_pack_1[0], output_attentions=True)
    out_p2 = forward_model_batch(model, b_pack_2[0], output_attentions=True)

    for layer_attn in out_p1.attentions:
        leak = cross_protocol_attention_leakage(layer_attn, b_pack_1[0]["protocol_ids"])
        assert leak == 0.0

    mask_b1 = b_pack_1[0]["global_protocol_ids"][0] == 1
    mask_b2 = b_pack_2[0]["global_protocol_ids"][0] == 1
    logits_b_under_a1 = out_p1.logits[0, mask_b1]
    logits_b_under_a2 = out_p2.logits[0, mask_b2]
    # Note: Qwen3 eager attention computes internal softmax in float32 (~1e-7), whereas GPT-2 stays float64 (~1e-15).
    tol = 1e-6 if arch == "qwen3" else 1e-13
    assert torch.allclose(logits_b_under_a1, logits_b_under_a2, atol=tol, rtol=tol)

    # 2. Unmasked concatenation -> strictly positive cross-protocol attention leakage & shifted Beta logits.
    b_cat_1, _, _, _ = build_step_batches_from_encoded(
        tok, enc_1, mode="naive_concat_unmasked", pack_seq_len=160, mask_dtype=torch.float64
    )
    b_cat_2, _, _, _ = build_step_batches_from_encoded(
        tok, enc_2, mode="naive_concat_unmasked", pack_seq_len=160, mask_dtype=torch.float64
    )
    out_c1 = forward_model_batch(model, b_cat_1[0], output_attentions=True)
    out_c2 = forward_model_batch(model, b_cat_2[0], output_attentions=True)
    max_cat_leak = max(
        cross_protocol_attention_leakage(a, b_cat_1[0]["protocol_ids"]) for a in out_c1.attentions
    )
    assert max_cat_leak > 0.01
    logits_b_cat1 = out_c1.logits[0, b_cat_1[0]["global_protocol_ids"][0] == 1]
    logits_b_cat2 = out_c2.logits[0, b_cat_2[0]["global_protocol_ids"][0] == 1]
    assert (logits_b_cat1 - logits_b_cat2).abs().max().item() > 1e-3


@pytest.mark.parametrize("arch", ["gpt2", "qwen3"])
@pytest.mark.parametrize("attn_impl", ["sdpa", "eager"])
@pytest.mark.parametrize("mode", ["protocol_pack_tok_norm", "protocol_pack_seq_norm"])
def test_forward_logits_and_backward_gradients_match_single_sequence(
    arch: str, attn_impl: str, mode: str
):
    _, tok = build_tiny_lm(seed=0, n_positions=256)
    vocab_n = len(tok)
    base_model = (
        _build_tiny_gpt2(seed=11, vocab_size=vocab_n)
        if arch == "gpt2"
        else _build_tiny_qwen3(seed=11, vocab_size=vocab_n)
    ).double()
    base_model.config._attn_implementation = attn_impl

    # Heterogeneous lengths (short PQA-like + long GEN-like) spanning multiple OBFD bins and micro-batches!
    examples = [
        {"prompt": "Q1:", "completion": " A"},
        {"prompt": "Write protocol:", "completion": " 1. Add 10 uL buffer.\n2. Vortex 30 s.\n3. Spin 5000 rpm."},
        {"prompt": "Audit step:", "completion": " False || Use 20 mM Tris pH 8.0"},
        {"prompt": "Order steps:", "completion": " [2, 0, 1]"},
        {"prompt": "Short check:", "completion": " True"},
    ]
    encoded = [
        (i, *encode_protocol_example(tok, r["prompt"], r["completion"], max_length=120))
        for i, r in enumerate(examples)
    ]

    # Path A: Standalone single-sequence execution (`batch_size=1`, no packing, no padding).
    m_single = copy.deepcopy(base_model)
    m_single.train()
    m_single.zero_grad(set_to_none=True)

    single_logits_by_idx: dict[int, torch.Tensor] = {}
    per_seq_nll_sums: list[torch.Tensor] = []
    per_seq_counts: list[int] = []
    per_seq_means: list[torch.Tensor] = []

    for orig_idx, ids, cm in encoded:
        inp = torch.tensor([ids], dtype=torch.long)
        cm_t = torch.tensor([cm], dtype=torch.float64)
        out_i = m_single(input_ids=inp)
        single_logits_by_idx[orig_idx] = out_i.logits[0].detach().clone()
        nll_i = -token_logprobs(out_i.logits, inp)
        mask_i = cm_t[:, 1:]
        cnt_i = count_example_completion_tokens(cm)
        sum_i = (nll_i * mask_i).sum()
        per_seq_nll_sums.append(sum_i)
        per_seq_counts.append(cnt_i)
        per_seq_means.append(sum_i / float(cnt_i))

    if mode == "protocol_pack_tok_norm":
        loss_single = torch.stack(per_seq_nll_sums).sum() / float(sum(per_seq_counts))
    else:
        loss_single = torch.stack(per_seq_means).mean()
    loss_single.backward()

    # Path B: Multi-bin, multi-micro-batch 4D OBFD packed execution (`max_bins_per_micro_batch=1`).
    m_packed = copy.deepcopy(base_model)
    m_packed.train()
    m_packed.zero_grad(set_to_none=True)

    batches, stats, step_toks, step_protos = build_step_batches_from_encoded(
        tok,
        encoded,
        mode=mode,
        pack_seq_len=96,
        max_bins_per_micro_batch=1,
        mask_dtype=torch.float64,
    )
    assert stats.n_bins >= 2

    logit_tol = 1e-6 if (arch == "qwen3" and attn_impl == "eager") else 1e-12
    grad_atol = 1e-6 if (arch == "qwen3" and attn_impl == "eager") else 1e-11
    grad_rtol = 1e-5 if (arch == "qwen3" and attn_impl == "eager") else 1e-9

    packed_loss_val = 0.0
    for b in batches:
        out_b = forward_model_batch(m_packed, b)
        # Verify forward logits match standalone single-sequence execution on every packed protocol!
        for row_idx in range(b["input_ids"].shape[0]):
            gids = b["global_protocol_ids"][row_idx]
            for orig_idx in torch.unique(gids[gids >= 0]).tolist():
                packed_slice = out_b.logits[row_idx, gids == orig_idx]
                assert torch.allclose(
                    packed_slice, single_logits_by_idx[orig_idx], atol=logit_tol, rtol=logit_tol
                )
        mb_loss = packed_sft_loss(
            out_b.logits,
            b,
            seq_norm=(mode == "protocol_pack_seq_norm"),
            step_total_completion_tokens=step_toks,
            step_valid_protocols=step_protos,
        )
        mb_loss.backward()
        packed_loss_val += float(mb_loss.detach().item())

    assert abs(packed_loss_val - float(loss_single.detach().item())) < logit_tol

    for (name_s, p_s), (name_p, p_p) in zip(
        m_single.named_parameters(), m_packed.named_parameters()
    ):
        assert name_s == name_p
        assert p_s.grad is not None and p_p.grad is not None
        assert torch.allclose(p_p.grad, p_s.grad, atol=grad_atol, rtol=grad_rtol), (
            f"Gradient mismatch on {name_s}: max_diff={(p_p.grad - p_s.grad).abs().max().item():.3e}"
        )


def test_tok_norm_vs_seq_norm_completion_length_weighting():
    """Verify `seq_norm` gives equal weight to short PQA and long GEN completions while `tok_norm` weights by length."""
    _, tok = build_tiny_lm(seed=3, n_positions=256)
    model = _build_tiny_qwen3(seed=3, vocab_size=len(tok)).double()

    short_ex = {"prompt": "PQA:", "completion": " A"}
    long_ex = {"prompt": "GEN:", "completion": " " + ("Mix 10 uL buffer and incubate 5 min. " * 4)}
    enc = [
        (0, *encode_protocol_example(tok, short_ex["prompt"], short_ex["completion"], 220)),
        (1, *encode_protocol_example(tok, long_ex["prompt"], long_ex["completion"], 220)),
    ]
    c_short = count_example_completion_tokens(enc[0][2])
    c_long = count_example_completion_tokens(enc[1][2])
    assert c_long > 15 * c_short

    batches, _, step_toks, step_protos = build_step_batches_from_encoded(
        tok, enc, mode="protocol_pack_seq_norm", pack_seq_len=240, mask_dtype=torch.float64
    )
    out = forward_model_batch(model, batches[0])

    # Individual completion NLL means:
    inp0 = torch.tensor([enc[0][1]], dtype=torch.long)
    cm0 = torch.tensor([enc[0][2]], dtype=torch.float64)
    l0 = float(sft_nll(model(inp0).logits, inp0, cm0, token_level=True).item())

    inp1 = torch.tensor([enc[1][1]], dtype=torch.long)
    cm1 = torch.tensor([enc[1][2]], dtype=torch.float64)
    l1 = float(sft_nll(model(inp1).logits, inp1, cm1, token_level=True).item())

    tok_loss = float(
        packed_sft_loss(out.logits, batches[0], seq_norm=False, step_total_completion_tokens=step_toks).item()
    )
    seq_loss = float(
        packed_sft_loss(out.logits, batches[0], seq_norm=True, step_valid_protocols=step_protos).item()
    )

    assert abs(seq_loss - 0.5 * (l0 + l1)) < 1e-12
    assert abs(tok_loss - (c_short * l0 + c_long * l1) / (c_short + c_long)) < 1e-12


@pytest.mark.parametrize("average_logprobs", [False, True])
def test_dpo_protocol_packing_matches_single_pair_execution(average_logprobs: bool):
    _, tok = build_tiny_lm(seed=5, n_positions=256)
    policy_base = _build_tiny_qwen3(seed=5, vocab_size=len(tok)).double()
    ref_model = _build_tiny_qwen3(seed=6, vocab_size=len(tok)).double()
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    pairs = [
        {"prompt": "Heat tube to:", "chosen": " 37 C for 10 min.", "rejected": " 999 C."},
        {"prompt": "Order steps:", "chosen": " [0, 1, 2]", "rejected": " [2, 1, 0]"},
        {"prompt": "Audit step:", "chosen": " False || Add 5 uL enzyme", "rejected": " True"},
    ]

    # Unpacked single-sequence reference path
    m_unpacked = copy.deepcopy(policy_base)
    m_unpacked.train()
    m_unpacked.zero_grad(set_to_none=True)

    c_lps, r_lps, rc_lps, rr_lps = [], [], [], []
    for pr in pairs:
        for comp, dst_pi, dst_ref in [
            (pr["chosen"], c_lps, rc_lps),
            (pr["rejected"], r_lps, rr_lps),
        ]:
            ids, cm = encode_example(tok, pr["prompt"], comp, max_length=120)
            b_one = collate(tok, [(ids, cm)])
            _, lp_pi, mask_pi = forward_logprobs(m_unpacked, b_one)
            dst_pi.append(sequence_logprob(lp_pi, mask_pi, average=average_logprobs)[0])
            with torch.no_grad():
                out_ref = ref_model(input_ids=b_one["input_ids"], attention_mask=b_one["attention_mask"])
                lp_ref = token_logprobs(out_ref.logits, b_one["input_ids"])
                dst_ref.append(sequence_logprob(lp_ref, b_one["completion_mask"][:, 1:].double(), average=average_logprobs)[0])

    loss_unpacked, _ = dpo_loss(
        torch.stack(c_lps),
        torch.stack(r_lps),
        torch.stack(rc_lps),
        torch.stack(rr_lps),
        beta=0.1,
    )
    loss_unpacked.backward()

    # Packed 4D DPO path (`protocol_pack_dpo` across multiple bins)
    m_packed = copy.deepcopy(policy_base)
    m_packed.train()
    m_packed.zero_grad(set_to_none=True)

    dpo_batches, dpo_stats, avg_flag = build_dpo_step_batches(
        tok,
        pairs,
        mode="protocol_pack_dpo",
        average_logprobs=average_logprobs,
        max_seq_len=120,
        pack_seq_len=96,
        max_bins_per_micro_batch=2,
        mask_dtype=torch.float64,
    )
    assert avg_flag is average_logprobs
    assert dpo_stats.n_bins >= 2

    ref_c, ref_r = packed_dpo_pair_logprobs(
        ref_model, dpo_batches, n_pairs=len(pairs), average_logprobs=average_logprobs, frozen=True
    )
    pi_c, pi_r = packed_dpo_pair_logprobs(
        m_packed, dpo_batches, n_pairs=len(pairs), average_logprobs=average_logprobs, frozen=False
    )
    assert torch.allclose(pi_c, torch.stack(c_lps), atol=1e-12, rtol=1e-11)
    assert torch.allclose(pi_r, torch.stack(r_lps), atol=1e-12, rtol=1e-11)

    loss_packed, _ = dpo_loss(pi_c, pi_r, ref_c.double(), ref_r.double(), beta=0.1)
    loss_packed.backward()

    assert abs(float(loss_packed.item()) - float(loss_unpacked.item())) < 1e-12
    for (n1, p1), (n2, p2) in zip(m_unpacked.named_parameters(), m_packed.named_parameters()):
        assert n1 == n2
        assert torch.allclose(p2.grad, p1.grad, atol=1e-11, rtol=1e-9)


def test_all_5_modes_sft_and_dpo_iso_epoch_and_iso_wall_clock():
    sft_rows = [
        {"prompt": "Heat sample to:", "completion": " 37 C for 10 min."},
        {"prompt": "Spin tube at:", "completion": " 3000 rpm for 5 min."},
        {"prompt": "Order steps: [0] Spin [1] Mix", "completion": " [1, 0]"},
        {"prompt": "Write lysis protocol:", "completion": " 1. Add lysis buffer.\n2. Incubate 15 min.\n3. Centrifuge."},
    ]
    for mode in PACKING_MODES:
        res = train_sft_packed(
            sft_rows,
            mode=mode,
            epochs=1.0,
            examples_per_step=2,
            micro_batch_size=2,
            max_seq_len=96,
            pack_seq_len=128,
            lr=1e-3,
            seed=0,
            log_every=0,
        )
        assert res["steps_completed"] == 2
        assert res["examples_seen"] == 4
        assert res["active_tokens_per_sec"] > 0.0
        nll_eval = evaluate_completion_nll(
            res["model"], res["tokenizer"], sft_rows, max_seq_len=96, pack_seq_len=128
        )
        assert nll_eval["token_nll"] > 0.0
        assert nll_eval["seq_nll"] > 0.0

    # Iso-wall-clock mode check
    timed = train_sft_packed(
        sft_rows,
        mode="protocol_pack_seq_norm",
        epochs=None,
        time_budget_sec=0.05,
        examples_per_step=4,
        max_seq_len=96,
        pack_seq_len=128,
        lr=1e-3,
        seed=0,
        log_every=0,
    )
    assert timed["steps_completed"] >= 1

    # All DPO modes check
    dpo_rows = [
        {"prompt": "Heat sample to:", "chosen": " 37 C for 10 min.", "rejected": " freeze."},
        {"prompt": "Order steps:", "chosen": " [0, 1]", "rejected": " [1, 0]"},
    ]
    for d_mode in DPO_PACKING_MODES:
        d_res = train_dpo_packed(
            dpo_rows,
            mode=d_mode,
            epochs=1.0,
            pairs_per_step=2,
            max_seq_len=96,
            pack_seq_len=128,
            lr=1e-3,
            seed=0,
            log_every=0,
        )
        assert d_res["steps_completed"] == 1
        assert d_res["reference_unchanged"] is True
