"""cu_seqlens packing: invariants, flat metadata and zero cross-document attention on a real model."""
from __future__ import annotations

import json
import random

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from posttrain import varlen_packing as vp
from posttrain.protocol_trajectory_dataset import build_training_corpus, hashing_encoder, write_corpus


def _docs(lengths, seed=0):
    rng = random.Random(seed)
    return [{"doc_key": f"d{i}", "input_ids": [rng.randrange(3, 120) for _ in range(L)]} for i, L in enumerate(lengths)]


def test_pack_invariants_and_efficiency():
    packs = vp.pack_documents(_docs([37, 5, 64, 12, 30, 2, 50, 9]), max_seq_len=64)
    for p in packs:
        vp.validate_pack(p)
        assert len(p.input_ids) == 64
    keys = sorted(k for p in packs for k in p.doc_keys)
    assert keys == sorted(f"d{i}" for i in range(8))
    st = vp.packing_stats(packs)
    assert st["documents"] == 8 and st["tokens"] == 37 + 5 + 64 + 12 + 30 + 2 + 50 + 9
    assert st["rows"] == 4


def test_overflow_policies_and_loss_mask():
    long = {"doc_key": "long", "input_ids": list(range(3, 3 + 150)), "loss_mask": [0] * 50 + [1] * 100}
    packs = vp.pack_documents([long], max_seq_len=64, overflow="split")
    assert sorted(k for p in packs for k in p.doc_keys) == ["long@0", "long@1", "long@2"]
    for p in packs:
        vp.validate_pack(p)
    with pytest.raises(ValueError):
        vp.pack_documents([long], max_seq_len=64, overflow="error")
    t = vp.pack_documents([long], max_seq_len=64, overflow="truncate")
    assert len(t) == 1 and t[0].used_tokens == 64 and all(x == vp.IGNORE_INDEX for x in t[0].labels[:50]) and t[0].labels[50] != vp.IGNORE_INDEX


def test_flat_cu_seqlens_tiles_the_batch():
    packs = vp.pack_documents(_docs([10, 20, 30, 5]), max_seq_len=40)
    cu, mx = vp.flat_cu_seqlens(packs)
    assert cu[-1] == sum(len(p.input_ids) for p in packs)
    assert mx == max(max(p.max_seqlen, p.n_pad) for p in packs)
    cu2, _ = vp.flat_cu_seqlens(packs, include_padding=False)
    assert cu2[-1] == sum(p.used_tokens for p in packs)
    b = vp.collate_varlen(packs)
    assert b["cu_seqlens_flat"].dtype == torch.int32
    assert b["input_ids"].shape == (len(packs), 40)
    assert vp.doc_ids_from_cu_seqlens(packs[0].cu_seqlens, 40) == packs[0].doc_ids


def test_block_mask_matches_cu_seqlens():
    packs = vp.pack_documents(_docs([7, 9, 4]), max_seq_len=24)
    b = vp.collate_varlen(packs)
    m = vp.block_causal_mask_from_doc_ids(b["doc_ids"])[0, 0] == 0
    cu = packs[0].cu_seqlens
    for q in range(cu[-1]):
        for k in range(24):
            doc_q = max(i for i in range(len(cu) - 1) if cu[i] <= q)
            expect = cu[doc_q] <= k <= q
            assert bool(m[q, k]) == expect


def _tiny_model(seed=0):
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=256, pad_token_id=0)
    return Qwen2ForCausalLM(cfg).eval()


def test_zero_cross_document_leakage_forward_and_backward():
    model = _tiny_model()
    packs = vp.pack_documents(_docs([20, 16, 11], seed=3), max_seq_len=56)
    assert len(packs) == 1 and packs[0].n_docs == 3
    batch = vp.collate_varlen(packs)
    for doc in range(3):
        probe = vp.attention_leakage_probe(model, batch, perturb_doc=doc)
        assert probe["max_logit_delta_other_docs"] == 0.0
        assert probe["max_grad_other_docs_wrt_perturbed_embeddings"] == 0.0


def test_packed_logits_equal_standalone_logits():
    model = _tiny_model(1)
    docs = _docs([18, 9, 25], seed=5)
    packs = vp.pack_documents(docs, max_seq_len=64)
    batch = vp.collate_varlen(packs)
    mask = vp.block_causal_mask_from_doc_ids(batch["doc_ids"])
    with torch.no_grad():
        packed = model(input_ids=batch["input_ids"], attention_mask=mask, position_ids=batch["position_ids"]).logits
        p = packs[0]
        for k, key in enumerate(p.doc_keys):
            a, b = p.cu_seqlens[k], p.cu_seqlens[k + 1]
            ids = torch.tensor([p.input_ids[a:b]])
            alone = model(input_ids=ids).logits[0]
            assert torch.allclose(packed[0, a:b], alone, atol=1e-5), key


def test_naive_concatenation_leaks_negative_control():
    model = _tiny_model(2)
    packs = vp.pack_documents(_docs([12, 12], seed=7), max_seq_len=24)
    batch = vp.collate_varlen(packs)
    ids = batch["input_ids"].clone()
    ids2 = ids.clone()
    ids2[0, :12] = (ids2[0, :12] + 1) % 128
    with torch.no_grad():
        a = model(input_ids=ids).logits  # plain causal mask, monotonic positions
        b = model(input_ids=ids2).logits
    assert float((a[0, 12:] - b[0, 12:]).abs().max()) > 1e-4


def test_corpus_builder_end_to_end(tmp_path):
    recs = [
        {"protocol_id": "elisa", "steps": ["Wash 3 times with 300 \u00b5L PBST.", "Add 100 \u00b5L TMB and incubate 15 min at RT.",
                                           "Add 50 \u00b5L stop solution (2 N H2SO4).", "Read absorbance at 450 nm."]},
        {"protocol_id": "passage", "steps": ["Add 1 mL trypsin and incubate at 37 \u00b0C for 5 min.",
                                             "Centrifuge at 300 \u00d7g for 5 min.", "Resuspend pellet in 1 mL medium."]},
        {"protocol_id": "pcr", "steps": ["Add 2 \u00b5L template to each well.",
                                         "Run PCR: 95 \u00b0C 30 s, 55 \u00b0C 30 s, 72 \u00b0C 60 s for 30 cycles."]},
        {"protocol_id": "filler", "steps": ["We usually found it is important to be careful.", "Note: optional, see Figure 1."]},
    ]
    corpus = build_training_corpus(recs, encoder=hashing_encoder(), max_seq_len=4096, group_size=3, min_density_score=0)
    rep = corpus["report"]
    assert rep["n_kept"] == 3 and rep["dropped"] == {"filler_heavy": 1}
    assert rep["n_trajectories"] == 1 and corpus["trajectories"][0]["metrics"]["speedup_vs_serial"] > 1.0
    assert rep["packing"]["documents"] == 4
    paths = write_corpus(corpus, tmp_path)
    rows = [json.loads(x) for x in open(paths["packed"])]
    assert all(r["cu_seqlens"][0] == 0 for r in rows)
    traj = json.loads(open(paths["trajectories"]).readline())
    assert traj["schema"] == "protocol-trajectory/v1"


def test_windowed_bfd_prevents_short_long_task_segregation():
    rng = random.Random(11)
    docs = []
    for i in range(24):
        docs.append({"doc_key": f"traj_{i}", "input_ids": [rng.randrange(3, 120) for _ in range(48)]})
        docs.append({"doc_key": f"p2a_{i}", "input_ids": [rng.randrange(3, 120) for _ in range(8)]})

    global_packs = vp.pack_documents(docs, max_seq_len=64)
    # Global BFD pairs every 48-token traj with one 8-token p2a ONLY when 48+8<=64, or when traj=58
    docs_skew = []
    for i in range(24):
        docs_skew.append({"doc_key": f"traj_{i}", "input_ids": [rng.randrange(3, 120) for _ in range(58)]})
        docs_skew.append({"doc_key": f"p2a_{i}", "input_ids": [rng.randrange(3, 120) for _ in range(10)]})
    global_skew = vp.pack_documents(docs_skew, max_seq_len=64)
    # Under global BFD (58 + 10 > 64), rows 0..23 are 100% traj_* and all p2a_* land in tail rows 24..27!
    assert all(all(k.startswith("traj_") for k in p.doc_keys) for p in global_skew[:24])
    assert all(all(k.startswith("p2a_") for k in p.doc_keys) for p in global_skew[24:])

    win_skew = vp.pack_documents(docs_skew, max_seq_len=64, window_size=8)
    for p in win_skew + global_packs:
        vp.validate_pack(p)
    # With window_size=8, p2a_* rows are distributed evenly across the entire epoch rather than only at the tail
    p2a_row_indices = [idx for idx, p in enumerate(win_skew) if any(k.startswith("p2a_") for k in p.doc_keys)]
    assert min(p2a_row_indices) < len(win_skew) // 4
    assert max(p2a_row_indices) > (3 * len(win_skew)) // 4


def test_per_document_nll_matches_standalone_per_sequence_average():
    import torch.nn.functional as F

    model = _tiny_model(4)
    docs = [
        {"doc_key": "long_traj", "input_ids": list(range(5, 45)), "loss_mask": [0] * 10 + [1] * 30},
        {"doc_key": "short_p2a", "input_ids": list(range(50, 60)), "loss_mask": [0] * 4 + [1] * 6},
    ]
    packs = vp.pack_documents(docs, max_seq_len=64)
    batch = vp.collate_varlen(packs)
    mask = vp.block_causal_mask_from_doc_ids(batch["doc_ids"])
    with torch.no_grad():
        packed_logits = model(
            input_ids=batch["input_ids"], attention_mask=mask, position_ids=batch["position_ids"]
        ).logits
        seq_loss = vp.per_document_nll(packed_logits, batch["labels"], batch["doc_ids"])

        standalone_losses = []
        for d in docs:
            ids = torch.tensor([d["input_ids"]], dtype=torch.long)
            labs = [t if m else vp.IGNORE_INDEX for t, m in zip(d["input_ids"], d["loss_mask"])]
            labs[0] = vp.IGNORE_INDEX
            lab_t = torch.tensor([labs], dtype=torch.long)
            logits_d = model(input_ids=ids).logits
            standalone_losses.append(
                F.cross_entropy(logits_d[0, :-1], lab_t[0, 1:], ignore_index=vp.IGNORE_INDEX)
            )
        expected = torch.stack(standalone_losses).mean()
        assert torch.allclose(seq_loss, expected, atol=1e-5)
