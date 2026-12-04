"""Unit, formal-verifier, 4D-packing, and anti-reward-hacking tests for ``posttrain/protocol_dag_rlvr.py``."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from labrl.envs import make_verifiable_env
from posttrain.advantages import gdpo_advantages, grpo_advantages
from posttrain.protocol_dag_rlvr import (
    DEFAULT_DAG_GDPO_WEIGHTS,
    PROTOCOL_DAG_DSL_HEADER,
    PROTOCOL_DAG_SCHEMA,
    AbstainOnVagueQuantityRule,
    CallableDAGBackend,
    DAGEdge,
    DAGNode,
    DeterministicRuleEngine,
    FormalProtocolDAGVerifier,
    LiveAPIDAGBackend,
    NonStandardProtocolDAGCompiler,
    ProtocolDAG,
    ProtocolDAGRLVREnv,
    ResourceWellSpec,
    TipAndCapHygieneRule,
    TransformersCausalLMDAGBackend,
    UnitShorthandRule,
    build_lazy_linearized_dag,
    build_reference_protocol_dags,
    compute_dag_rlvr_reward,
    generate_nonstandard_protocol_dataset,
    main as cli_main,
    pack_protocol_dag_sequences,
    parse_protocol_dag,
    perturb_protocol_dag,
    probe_dag_pack_attention_leakage,
    protocol_dag_seq_norm_loss,
    serialize_protocol_dag,
)
from posttrain.protocol_packing import packed_sft_loss
from posttrain.tiny import build_tiny_lm
from posttrain.varlen_packing import IGNORE_INDEX


def _tiny_qwen2(seed: int = 0, vocab_size: int = 260) -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=2048,
        pad_token_id=0,
        attention_dropout=0.0,
    )
    return Qwen2ForCausalLM(cfg).eval()


# ---------------------------------------------------------------------------
# 1. Canonical autolab-protocol-dag/v1 Serialization & Topological 4D Packing
# ---------------------------------------------------------------------------


def test_canonical_json_and_dsl_roundtrip_and_strict_schema() -> None:
    dags = build_reference_protocol_dags()
    for dag in dags:
        j_str = serialize_protocol_dag(dag, fmt="json")
        parsed_j = parse_protocol_dag(f"<think>Topological trace ok.</think>\n[ANSWER_START]{j_str}[ANSWER_END]")
        assert parsed_j.to_dict() == dag.to_dict()

        dsl_str = serialize_protocol_dag(dag, fmt="dsl")
        assert dsl_str.startswith(PROTOCOL_DAG_DSL_HEADER)
        parsed_dsl = parse_protocol_dag(f"```dsl\n{dsl_str}\n```")
        assert parsed_dsl.protocol_id == dag.protocol_id
        assert len(parsed_dsl.nodes) == len(dag.nodes)
        assert parsed_dsl.transitive_reduction_edges() == dag.transitive_reduction_edges()

    # Reject bool masquerading as integer nanoliter delta or rank
    bad = dag.to_dict()
    bad["nodes"][0]["volume_deltas_nl"]["tube_A"] = True
    with pytest.raises(ValueError, match="strict int"):
        ProtocolDAG.from_dict(bad)

    bad_schema = dag.to_dict()
    bad_schema["schema"] = "wrong-schema/v0"
    with pytest.raises(ValueError, match="Expected schema"):
        ProtocolDAG.from_dict(bad_schema)


def test_4d_dag_packing_zero_cross_sample_leakage_and_seq_norm_equivalence() -> None:
    refs = build_reference_protocol_dags()
    abstain_dag = ProtocolDAG(
        protocol_id="short_abstain",
        abstained=True,
        abstain_reasons=["ambiguous_vague_quantity: a splash of buffer"],
    )
    examples = [
        {"protocol_id": refs[0].protocol_id, "prompt": "Compile dual PCR:", "dag": refs[0]},
        {"protocol_id": abstain_dag.protocol_id, "prompt": "Add a splash of buffer:", "dag": abstain_dag},
        {"protocol_id": refs[1].protocol_id, "prompt": "Compile quench:", "dag": refs[1]},
    ]

    model, tok = build_tiny_lm(seed=3, n_positions=1536)
    tok.model_max_length = 65536
    batch, stats = pack_protocol_dag_sequences(
        examples,
        tokenizer=tok,
        fmt="dsl",
        pack_seq_len=1536,
        max_seq_len=640,
        pad_to_pack_seq_len=True,
    )
    assert batch["mode"] == "protocol_pack_seq_norm"
    assert batch["attention_mask"].ndim == 4
    assert stats.n_protocols == 3
    assert stats.n_bins == 1  # All 3 DSL DAGs pack into a single 1536-token row!

    # Check cu_seqlens, position_ids reset, and IGNORE_INDEX boundary labels
    cu = batch["cu_seqlens"][0].tolist()
    assert cu[0] == 0 and len(cu) == 4
    for doc_idx, (a, b) in enumerate(zip(cu, cu[1:])):
        assert batch["position_ids"][0, a:b].tolist() == list(range(b - a))
        assert set(batch["protocol_ids"][0, a:b].tolist()) == {doc_idx}
        assert int(batch["labels"][0, a].item()) == IGNORE_INDEX

    # Exact 0.0 cross-DAG attention, forward logit, and backward gradient leakage on GPT-2
    for d_idx in range(3):
        leak = probe_dag_pack_attention_leakage(model, batch, row=0, perturb_dag=d_idx, seed=11 + d_idx)
        assert leak["post_softmax_cross_dag_attn_leakage"] == 0.0
        assert leak["max_logit_delta_other_dags"] == 0.0
        assert leak["max_grad_other_dags_wrt_perturbed_embeddings"] == 0.0

    # Also verify 0.0 forward/backward leakage on RoPE-based Qwen2 architecture
    qwen = _tiny_qwen2(seed=5, vocab_size=max(260, len(tok) + 8))
    for d_idx in range(3):
        q_leak = probe_dag_pack_attention_leakage(qwen, batch, row=0, perturb_dag=d_idx, seed=21 + d_idx)
        assert q_leak["max_logit_delta_other_dags"] == 0.0
        assert q_leak["max_grad_other_dags_wrt_perturbed_embeddings"] == 0.0

    # Verify packed logits & seq_norm NLL match standalone single-sequence execution
    model.eval()
    with torch.no_grad():
        packed_logits = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            position_ids=batch["position_ids"],
        ).logits
        seq_norm = float(protocol_dag_seq_norm_loss(packed_logits, batch).item())

        standalone_losses: list[float] = []
        for doc_idx, (a, b) in enumerate(zip(cu, cu[1:])):
            single_ids = batch["input_ids"][:, a:b]
            single_cm = batch["completion_mask"][:, a:b]
            single_proto = torch.zeros_like(single_ids)
            single_logits = model(input_ids=single_ids).logits
            torch.testing.assert_close(packed_logits[0, a:b], single_logits[0], atol=1e-5, rtol=1e-4)
            single_batch = {
                "input_ids": single_ids,
                "completion_mask": single_cm,
                "protocol_ids": single_proto,
                "global_protocol_ids": single_proto,
            }
            standalone_losses.append(float(packed_sft_loss(single_logits, single_batch, seq_norm=True).item()))

    assert seq_norm == pytest.approx(sum(standalone_losses) / len(standalone_losses), abs=1e-5)

    # Negative control: unmasked 2D causal forward leaks across packed DAG boundaries
    ids_orig = batch["input_ids"].clone()
    ids_mod = ids_orig.clone()
    ids_mod[0, cu[0] : cu[1]] = (ids_mod[0, cu[0] : cu[1]] + 3) % len(tok)
    with torch.no_grad():
        unmasked_a = model(input_ids=ids_orig).logits
        unmasked_b = model(input_ids=ids_mod).logits
    assert float((unmasked_a[0, cu[1] : cu[2]] - unmasked_b[0, cu[1] : cu[2]]).abs().max().item()) > 1e-4


# ---------------------------------------------------------------------------
# 2. Non-Standard Perturbations, Pluggable Backends & CEGAR Self-Repair
# ---------------------------------------------------------------------------


def test_nonstandard_discourse_compiler_inversions_parallel_loops_and_vague_traps() -> None:
    suite = generate_nonstandard_protocol_dataset(seed=0, include_vague_traps=True)
    compiler = NonStandardProtocolDAGCompiler()

    seen_tags: set[str] = set()
    for item in suite:
        seen_tags.update(item.perturbation_tags)
        res = compiler.compile(item.prompt_text, vessels=item.gold_dag.vessels)
        assert res.certificate.passed, f"{item.protocol_id} failed formal check: {res.certificate.violations}"
        assert res.rule_score == pytest.approx(1.0)
        pkt = compute_dag_rlvr_reward(
            res.dag.to_canonical_json(),
            item.gold_dag,
            prompt=item.prompt_text,
            requires_abstention=item.requires_abstention,
        )
        assert pkt.scalar == pytest.approx(1.0, abs=1e-5), f"{item.protocol_id}: {pkt.telemetry}"

    assert {
        "colloquial_shorthand",
        "retroactive_inversion",
        "parallel_discourse",
        "wash_loop_macro",
        "vague_quantity_trap",
    }.issubset(seen_tags)

    # Direct explicit test of leading "Prior to <gerund>, <earlier>" + "Meanwhile" + shorthand
    custom_prompt = (
        "Protocol custom_retro [Deck: stock_buf(init=1000000nL,cap=2000000nL,kind=reagent_stock), "
        "tube_A(init=20000nL,cap=500000nL,kind=vessel), tube_B(init=20000nL,cap=500000nL,kind=vessel)]:\n"
        "Prior to adding 50 \u03bcL of stock_buf to tube_A, chill tube_A on ice for 5 min. "
        "Meanwhile, in a separate tube (tube_B), incubate tube_B at RT overnight. "
        "Once both tubes are ready, transfer 20 \u03bcL from tube_B into tube_A."
    )
    res_custom = compiler.compile(custom_prompt)
    assert res_custom.certificate.passed
    ops_by_rank = [(n.op, n.topological_rank, n.temp_c, n.duration_s) for n in res_custom.dag.nodes]
    # Both chill(tube_A, 4C, 300s) and incubate(tube_B, 22C, 57600s) start at rank 0!
    rank0_ops = [x for x in ops_by_rank if x[1] == 0]
    assert len(rank0_ops) == 2
    assert any(op == "chill" and temp == 4.0 and dur == 300.0 for op, _, temp, dur in rank0_ops)
    assert any(op == "incubate" and temp == 22.0 and dur == 57_600.0 for op, _, temp, dur in rank0_ops)
    assert res_custom.dag.parallelism_speedup() > 1.005
    assert suite[0].gold_dag.parallelism_speedup() > 1.80


def test_cegar_self_repair_on_faulty_llm_drafts_and_pluggable_backends() -> None:
    gold_pcr = build_reference_protocol_dags()[0]

    # 1. Faulty LLM draft: inverted topological_rank, uncanonicalized shorthand temp_c=None,
    #    missing Bernstein RAW edge (a1 -> a2 omitted!), open capped vessel before vortex.
    capped_deck = {
        "buf": ResourceWellSpec("buf", initial_volume_nl=500_000, capacity_nl=1_000_000, kind="reagent_stock"),
        "lysis_tube": ResourceWellSpec("lysis_tube", initial_volume_nl=50_000, capacity_nl=1_500_000, initial_capped=True, kind="vessel"),
    }
    broken_draft = ProtocolDAG(
        protocol_id="faulty_draft",
        vessels=capped_deck,
        nodes=[
            DAGNode("s0", "open_cap", "uncap lysis_tube", 5.0, reads_resources=("lysis_tube",), writes_resources=("lysis_tube",), topological_rank=5),
            DAGNode(
                "s1",
                "add",
                "add 50 uL of buf to lysis_tube",
                20.0,
                reads_resources=(),  # Missing resource declaration!
                writes_resources=("lysis_tube",),
                volume_deltas_nl={"buf": -50_000, "lysis_tube": 50_000},
                topological_rank=2,  # Rank inversion: s0(5) -> s1(2)
                tip_policy="none",
            ),
            DAGNode(
                "s2",
                "incubate",
                "incubate lysis_tube on ice for 2 min",
                120.0,
                temp_c=None,  # Uncanonicalized "on ice"!
                reads_resources=("lysis_tube",),
                writes_resources=("lysis_tube",),
                topological_rank=0,
            ),
            DAGNode(
                "s3",
                "vortex",
                "vortex lysis_tube for 15 s",  # Missing close_cap before vortex!
                15.0,
                reads_resources=("lysis_tube",),
                writes_resources=("lysis_tube",),
                topological_rank=0,
            ),
        ],
        edges=[
            DAGEdge("s0", "s1", hazard="RAW"),
            # Missing edges s1 -> s2 and s2 -> s3 -> Bernstein hazards!
        ],
    )

    feedback_seen: list[str | None] = []

    def _faulty_llm(prompt: str, feedback: str | None, it: int) -> str:
        del prompt, it
        feedback_seen.append(feedback)
        return json.dumps(broken_draft.to_dict(canonical_order=False))

    compiler = NonStandardProtocolDAGCompiler(
        backend=CallableDAGBackend(_faulty_llm),
        enable_symbolic_cegar_repair=True,
    )
    result = compiler.compile(
        "Uncap lysis_tube, add 50 uL buf, incubate on ice for 2 min, vortex for 15 s.",
        vessels=capped_deck,
        max_cegar_iters=3,
    )
    assert result.certificate.passed
    assert result.rule_score == pytest.approx(1.0)
    assert result.iterations == 2
    assert result.trace[0].passed is False and result.trace[0].violation_count >= 4
    assert result.trace[1].passed is True and result.trace[1].violation_count == 0
    assert any(n.op == "close_cap" for n in result.dag.nodes)
    inc_nodes = [n for n in result.dag.nodes if n.op == "incubate"]
    assert inc_nodes[0].temp_c == 4.0

    # 2. Pure LLM-feedback CEGAR (symbolic repair disabled): backend repairs syntax/cycle from feedback
    def _feedback_driven_llm(prompt: str, feedback: str | None, it: int) -> str:
        del prompt
        if it == 0:
            return "{broken json"
        if it == 1:
            assert feedback is not None and "parse_error" in feedback
            cyc = copy.deepcopy(gold_pcr)
            cyc.edges.append(DAGEdge("m0", "a0"))
            return json.dumps(cyc.to_dict(canonical_order=False))
        assert feedback is not None and "directed_cycle" in feedback
        return gold_pcr.to_canonical_json()

    llm_only_compiler = NonStandardProtocolDAGCompiler(
        backend=CallableDAGBackend(_feedback_driven_llm),
        enable_symbolic_cegar_repair=False,
    )
    res_fb = llm_only_compiler.compile("Dual PCR", vessels=gold_pcr.vessels, max_cegar_iters=4)
    assert res_fb.certificate.passed
    assert res_fb.iterations == 3

    # 3. LiveAPIDAGBackend contract across OpenAI, Gemini, and Anthropic JSON schemas
    gold_payload = gold_pcr.to_canonical_json()
    for provider in ("openai", "gemini", "anthropic"):
        captured: dict[str, Any] = {}

        def _mock_transport(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float) -> dict[str, Any]:
            captured["url"] = url
            captured["headers"] = headers
            captured["payload"] = payload
            captured["timeout"] = timeout
            if provider == "openai":
                return {"choices": [{"message": {"content": gold_payload}}]}
            if provider == "gemini":
                return {"candidates": [{"content": {"parts": [{"text": gold_payload}]}}]}
            return {"content": [{"type": "tool_use", "input": json.loads(gold_payload)}]}

        api_backend = LiveAPIDAGBackend(
            provider=provider,
            model="test-model",
            api_key="test-key",
            transport_fn=_mock_transport,
        )
        api_res = NonStandardProtocolDAGCompiler(api_backend).compile("Dual PCR", vessels=gold_pcr.vessels)
        assert api_res.certificate.passed
        assert "test-model" in json.dumps(captured["payload"]) or "test-model" in captured["url"]

    # 4. TransformersCausalLMDAGBackend smoke generation on tiny in-memory GPT-2
    tiny_m, tiny_tok = build_tiny_lm(seed=0, n_positions=128)
    hf_backend = TransformersCausalLMDAGBackend(tiny_m, tiny_tok, max_new_tokens=8)
    raw_gen = hf_backend.generate_dag_candidate("Add 10 uL buffer to tube_A.")
    assert isinstance(raw_gen, str)


# ---------------------------------------------------------------------------
# 3. Formal Verifier Rejection of Cycles, Races, Cut Underflow & Deadlines
# ---------------------------------------------------------------------------


def test_formal_verifier_rejects_cycles_and_rank_certificate_inversions() -> None:
    verifier = FormalProtocolDAGVerifier()
    base = build_reference_protocol_dags()[0]
    assert verifier.verify(base).passed

    # Directed cycle m0 -> a0
    cyclic = copy.deepcopy(base)
    cyclic.edges.append(DAGEdge("m0", "a0", hazard="CAUSAL"))
    cert_cyc = verifier.verify(cyclic)
    assert not cert_cyc.passed and not cert_cyc.acyclicity_ok
    assert any(v.code == "directed_cycle" for v in cert_cyc.violations)

    # Acyclic graph, but invalid rank certificate tau(a0)=3 >= tau(a1)=1
    bad_rank = copy.deepcopy(base)
    bad_rank.nodes = [
        DAGNode(
            node_id=n.node_id,
            op=n.op,
            text=n.text,
            duration_s=n.duration_s,
            temp_c=n.temp_c,
            reads_resources=n.reads_resources,
            writes_resources=n.writes_resources,
            volume_deltas_nl=n.volume_deltas_nl,
            topological_rank=(5 if n.node_id == "a0" else n.topological_rank),
            tip_policy=n.tip_policy,
        )
        for n in base.nodes
    ]
    cert_rank = verifier.verify(bad_rank)
    assert not cert_rank.passed and not cert_rank.acyclicity_ok
    assert any(v.code == "rank_certificate_inversion" for v in cert_rank.violations)


def test_formal_verifier_rejects_bernstein_races_and_non_confluent_extensions() -> None:
    verifier = FormalProtocolDAGVerifier()
    # Two unordered parallel branches writing/reading the SAME stateful reaction vessel `tube_A`!
    racy_dag = ProtocolDAG(
        protocol_id="racy_vessel",
        vessels={
            "buf_1": ResourceWellSpec("buf_1", 500_000, 1_000_000, kind="reagent_stock"),
            "buf_2": ResourceWellSpec("buf_2", 500_000, 1_000_000, kind="reagent_stock"),
            "tube_A": ResourceWellSpec("tube_A", 10_000, 500_000, kind="vessel"),
        },
        nodes=[
            DAGNode(
                "u0",
                "add",
                "add 50 uL buf_1 to tube_A",
                20.0,
                reads_resources=("buf_1",),
                writes_resources=("tube_A",),
                volume_deltas_nl={"buf_1": -50_000, "tube_A": 50_000},
                topological_rank=0,
                tip_policy="fresh_tip",
            ),
            DAGNode(
                "v0",
                "heat",
                "heat tube_A at 95 C for 2 min",
                120.0,
                temp_c=95.0,
                reads_resources=("tube_A",),
                writes_resources=("tube_A",),
                topological_rank=0,
            ),
        ],
        edges=[],  # Missing causal ordering between add and heat on tube_A!
    )
    cert = verifier.verify(racy_dag)
    assert not cert.passed
    assert not cert.bernstein_ok
    assert not cert.confluence_ok
    codes = {v.code for v in cert.violations}
    assert "concurrent_data_hazard" in codes
    assert "non_confluent_extensions" in codes


def test_formal_verifier_rejects_concurrent_shared_source_underflow_and_overflow() -> None:
    verifier = FormalProtocolDAGVerifier()

    # Subtle concurrent shared-source draw trap:
    # stock_buf starts with 100,000 nL (100 uL).
    # Branch 1 draws -60,000 nL (b1_draw) and THEN refills +50,000 nL (b1_refill).
    # Branch 2 concurrently draws -60,000 nL (b2_draw).
    # Total net final volume = 100,000 - 60,000 + 50,000 - 60,000 = +30,000 nL >= 0!
    # A naive sequential check along (b1_draw -> b1_refill -> b2_draw) sees [40k, 90k, 30k] >= 0!
    # Yet the valid concurrent poset cut I* = {b1_draw, b2_draw} hits 100,000 - 120,000 = -20,000 nL!
    concurrent_underflow = ProtocolDAG(
        protocol_id="shared_source_cut_underflow",
        vessels={
            "stock_buf": ResourceWellSpec("stock_buf", initial_volume_nl=100_000, capacity_nl=500_000, kind="reagent_stock"),
            "refill_src": ResourceWellSpec("refill_src", initial_volume_nl=200_000, capacity_nl=500_000, kind="reagent_stock"),
            "tube_1": ResourceWellSpec("tube_1", initial_volume_nl=0, capacity_nl=200_000, kind="vessel"),
            "tube_2": ResourceWellSpec("tube_2", initial_volume_nl=0, capacity_nl=200_000, kind="vessel"),
        },
        nodes=[
            DAGNode(
                "b1_draw",
                "add",
                "draw 60 uL stock_buf to tube_1",
                20.0,
                reads_resources=("stock_buf",),
                writes_resources=("tube_1",),
                volume_deltas_nl={"stock_buf": -60_000, "tube_1": 60_000},
                topological_rank=0,
                tip_policy="fresh_tip",
            ),
            DAGNode(
                "b1_refill",
                "transfer",
                "refill 50 uL from refill_src to stock_buf",
                20.0,
                reads_resources=("refill_src",),
                writes_resources=("stock_buf",),
                volume_deltas_nl={"refill_src": -50_000, "stock_buf": 50_000},
                topological_rank=1,
                tip_policy="fresh_tip",
            ),
            DAGNode(
                "b2_draw",
                "add",
                "draw 60 uL stock_buf to tube_2",
                20.0,
                reads_resources=("stock_buf",),
                writes_resources=("tube_2",),
                volume_deltas_nl={"stock_buf": -60_000, "tube_2": 60_000},
                topological_rank=0,
                tip_policy="fresh_tip",
            ),
        ],
        edges=[
            DAGEdge("b1_draw", "b1_refill", hazard="CAUSAL"),
        ],
    )
    cert_uf = verifier.verify(concurrent_underflow)
    assert not cert_uf.passed and not cert_uf.volume_safety_ok
    uf_witnesses = [v for v in cert_uf.violations if v.code == "volume_underflow"]
    assert uf_witnesses and uf_witnesses[0].witness["min_volume_nl"] == -20_000
    assert set(uf_witnesses[0].witness["cut_nodes"]) == {"b1_draw", "b2_draw"}

    # Well overflow (> capacity_nl)
    overflow_dag = ProtocolDAG(
        protocol_id="well_overflow",
        vessels={
            "stock": ResourceWellSpec("stock", initial_volume_nl=500_000, capacity_nl=1_000_000, kind="reagent_stock"),
            "pcr_well": ResourceWellSpec("pcr_well", initial_volume_nl=150_000, capacity_nl=200_000, kind="vessel"),
        },
        nodes=[
            DAGNode(
                "n0",
                "add",
                "add 80 uL stock to pcr_well",
                20.0,
                reads_resources=("stock",),
                writes_resources=("pcr_well",),
                volume_deltas_nl={"stock": -80_000, "pcr_well": 80_000},
                topological_rank=0,
                tip_policy="fresh_tip",
            ),
        ],
        edges=[],
    )
    cert_of = verifier.verify(overflow_dag)
    assert not cert_of.passed and not cert_of.volume_safety_ok
    assert any(v.code == "volume_overflow" for v in cert_of.violations)


def test_formal_verifier_rejects_infeasible_bellman_ford_deadlines() -> None:
    verifier = FormalProtocolDAGVerifier()

    # Cross-branch deadline contradiction:
    # root (20s) -> slow_hold (600s) -> merge
    # root -> merge has tight quench deadline max_lag_s = 30.0s!
    # Therefore t_merge - t_root >= 20 + 600 = 620s AND t_merge - t_root <= 20 + 30 = 50s -> Negative cycle!
    infeasible_dag = ProtocolDAG(
        protocol_id="cross_branch_deadline_conflict",
        vessels={
            "tube_A": ResourceWellSpec("tube_A", 50_000, 500_000, kind="vessel"),
            "tube_B": ResourceWellSpec("tube_B", 50_000, 500_000, kind="vessel"),
        },
        nodes=[
            DAGNode("root", "chill", "chill tube_A", 20.0, temp_c=4.0, reads_resources=("tube_A",), writes_resources=("tube_A",), topological_rank=0),
            DAGNode("slow_hold", "incubate", "incubate tube_B 10 min", 600.0, temp_c=37.0, reads_resources=("tube_B",), writes_resources=("tube_B",), topological_rank=1),
            DAGNode(
                "merge",
                "transfer",
                "transfer 10 uL from tube_B into tube_A",
                20.0,
                reads_resources=("tube_B",),
                writes_resources=("tube_A", "tube_B"),
                volume_deltas_nl={"tube_B": -10_000, "tube_A": 10_000},
                topological_rank=2,
                tip_policy="fresh_tip",
            ),
        ],
        edges=[
            DAGEdge("root", "slow_hold", min_lag_s=0.0, hazard="SYNC"),
            DAGEdge("slow_hold", "merge", min_lag_s=0.0, hazard="RAW"),
            DAGEdge("root", "merge", min_lag_s=0.0, max_lag_s=30.0, hazard="RAW"),
        ],
    )
    cert = verifier.verify(infeasible_dag)
    assert not cert.passed and not cert.deadline_feasible_ok
    assert any(v.code == "negative_deadline_cycle" for v in cert.violations)


def test_deterministic_hygiene_and_abstention_rules() -> None:
    hygiene = TipAndCapHygieneRule()
    # Dirty cross-vessel tip reuse + vortexing an uncapped tube
    dirty_dag = ProtocolDAG(
        protocol_id="dirty_hygiene",
        vessels={
            "src_1": ResourceWellSpec("src_1", 200_000, 500_000, kind="reagent_stock"),
            "src_2": ResourceWellSpec("src_2", 200_000, 500_000, kind="reagent_stock"),
            "tube_A": ResourceWellSpec("tube_A", 10_000, 500_000, initial_capped=True, kind="vessel"),
        },
        nodes=[
            DAGNode("n0", "open_cap", "uncap tube_A", 5.0, reads_resources=("tube_A",), writes_resources=("tube_A",), topological_rank=0),
            DAGNode("n1", "add", "add 10 uL src_1", 20.0, reads_resources=("src_1",), writes_resources=("tube_A",), volume_deltas_nl={"src_1": -10_000, "tube_A": 10_000}, topological_rank=1, tip_policy="fresh_tip"),
            DAGNode("n2", "add", "add 10 uL src_2", 20.0, reads_resources=("src_2",), writes_resources=("tube_A",), volume_deltas_nl={"src_2": -10_000, "tube_A": 10_000}, topological_rank=2, tip_policy="reuse_same_vessel"),
            DAGNode("n3", "vortex", "vortex tube_A", 15.0, reads_resources=("tube_A",), writes_resources=("tube_A",), topological_rank=3),
        ],
        edges=[
            DAGEdge("n0", "n1"),
            DAGEdge("n1", "n2"),
            DAGEdge("n2", "n3"),
        ],
    )
    res_h = hygiene.evaluate(dirty_dag)
    assert not res_h.passed
    assert any("cross-vessel tip contamination" in v for v in res_h.violations)
    assert any("uncapped open vessel" in v for v in res_h.violations)

    abstain_rule = AbstainOnVagueQuantityRule()
    hallucinated = build_reference_protocol_dags()[0]
    res_trap = abstain_rule.evaluate(hallucinated, prompt_text="Add a splash of pcr_buf to tube_A.")
    assert not res_trap.passed and res_trap.score == 0.0


# ---------------------------------------------------------------------------
# 4. Anti-Reward-Hacking 4-Channel Verifiable Reward, Over-Serialization & CLI
# ---------------------------------------------------------------------------


def test_4channel_rlvr_hard_gate_anti_overserialization_and_gdpo_env(tmp_path: Path) -> None:
    dataset = generate_nonstandard_protocol_dataset(seed=0, include_vague_traps=True)
    pcr_item = dataset[0]
    vague_item = dataset[-1]

    # 1. Perfect parallel DAG gets 1.0 across all 4 channels
    pkt_gold = compute_dag_rlvr_reward(
        pcr_item.gold_dag.to_canonical_json(),
        pcr_item.gold_dag,
        prompt=pcr_item.prompt_text,
    )
    assert pkt_gold.scalar == pytest.approx(1.0)
    assert all(v == pytest.approx(1.0) for v in pkt_gold.channels.values())

    # 2. Lazy over-serialized linear chain (0 -> 1 -> ... -> n-1) is sharply penalized in r_dag_f1
    lazy_dag = build_lazy_linearized_dag(pcr_item.gold_dag)
    pkt_lazy = compute_dag_rlvr_reward(
        lazy_dag.to_canonical_json(),
        pcr_item.gold_dag,
        prompt=pcr_item.prompt_text,
    )
    assert pkt_lazy.channels["reward/r_formal"] == 1.0
    assert pkt_lazy.telemetry["concurrent_pair_recall"] == 0.0
    assert pkt_lazy.telemetry["parallelism_speedup_cand"] == pytest.approx(1.0)
    assert pkt_lazy.channels["reward/r_dag_f1"] < 0.15
    assert pkt_lazy.scalar < 0.65

    # 3. Hard gate: cyclic, underflow, lazy-abstain on concrete prompt, or <think> bloat -> ALL channels 0.0!
    cyclic_dag = copy.deepcopy(pcr_item.gold_dag)
    cyclic_dag.edges.append(DAGEdge("m0", "a0"))
    pkt_cyclic = compute_dag_rlvr_reward(
        json.dumps(cyclic_dag.to_dict(canonical_order=False)),
        pcr_item.gold_dag,
        prompt=pcr_item.prompt_text,
    )
    assert pkt_cyclic.scalar == 0.0
    assert all(v == 0.0 for v in pkt_cyclic.channels.values())

    lazy_abstain = ProtocolDAG(protocol_id="lazy", abstained=True, abstain_reasons=["skip"])
    pkt_lazy_abs = compute_dag_rlvr_reward(
        lazy_abstain.to_canonical_json(),
        pcr_item.gold_dag,
        prompt=pcr_item.prompt_text,
    )
    assert pkt_lazy_abs.scalar == 0.0
    assert all(v == 0.0 for v in pkt_lazy_abs.channels.values())

    bloated_think = "<think>" + ("bloat " * 100) + "</think>" + pcr_item.gold_dag.to_canonical_json()
    pkt_bloat = compute_dag_rlvr_reward(
        bloated_think,
        pcr_item.gold_dag,
        prompt=pcr_item.prompt_text,
        max_think_tokens=30,
    )
    assert pkt_bloat.scalar == 0.0
    assert all(v == 0.0 for v in pkt_bloat.channels.values())

    # 4. Vague-quantity trap: abstaining scores 1.0; hallucinating concrete volumes scores 0.0!
    pkt_vague_ok = compute_dag_rlvr_reward(
        vague_item.gold_dag.to_canonical_json(),
        vague_item.gold_dag,
        prompt=vague_item.prompt_text,
    )
    assert pkt_vague_ok.scalar == pytest.approx(1.0)

    pkt_vague_halluc = compute_dag_rlvr_reward(
        pcr_item.gold_dag.to_canonical_json(),
        vague_item.gold_dag,
        prompt=vague_item.prompt_text,
    )
    assert pkt_vague_halluc.scalar == 0.0
    assert all(v == 0.0 for v in pkt_vague_halluc.channels.values())

    # 5. GDPO & GRPO ranking inside VerifiableEnv ("protocol_dag_rlvr")
    env = make_verifiable_env("protocol_dag_rlvr")
    assert isinstance(env, ProtocolDAGRLVREnv)
    msgs = [
        [{"role": "user", "content": pcr_item.prompt_text}, {"role": "assistant", "content": pcr_item.gold_dag.to_canonical_json()}],
        [{"role": "user", "content": pcr_item.prompt_text}, {"role": "assistant", "content": lazy_dag.to_canonical_json()}],
        [{"role": "user", "content": pcr_item.prompt_text}, {"role": "assistant", "content": json.dumps(cyclic_dag.to_dict(canonical_order=False))}],
    ]
    meta = [pcr_item.to_dict()] * 3
    env_ret = env.step(msgs, meta)
    assert isinstance(env_ret.rewards, dict)
    gids = torch.zeros(3, dtype=torch.long)
    adv_gdpo = gdpo_advantages(env_ret.rewards, gids, weights=DEFAULT_DAG_GDPO_WEIGHTS)
    assert float(adv_gdpo[0]) > float(adv_gdpo[1]) > float(adv_gdpo[2])
    assert float(adv_gdpo.sum().item()) == pytest.approx(0.0, abs=1e-5)

    # 6. CLI --demo and --verify-file exit codes
    dag_path = tmp_path / "clean_dag.json"
    dag_path.write_text(pcr_item.gold_dag.to_canonical_json(indent=2), encoding="utf-8")
    out_json = tmp_path / "demo_out.json"
    assert cli_main(["--verify-file", str(dag_path)]) == 0
    assert cli_main(["--demo", "--pack-seq-len", "512", "--json-out", str(out_json)]) == 0
    demo_data = json.loads(out_json.read_text(encoding="utf-8"))
    assert all(row["scalar_reward"] == 1.0 for row in demo_data["compiled"])
    assert demo_data["packing_4d"]["leakage_probe"]["max_logit_delta_other_dags"] == 0.0

    bad_path = tmp_path / "cyclic_dag.json"
    bad_path.write_text(json.dumps(cyclic_dag.to_dict(canonical_order=False)), encoding="utf-8")
    assert cli_main(["--verify-file", str(bad_path)]) == 1


def test_unit_shorthand_rule_and_safe_concurrent_stock_draws() -> None:
    unit_rule = UnitShorthandRule()
    uncanon = ProtocolDAG(
        protocol_id="uncanon_shorthand",
        vessels={"tube_A": ResourceWellSpec("tube_A", 50_000, 500_000, kind="vessel")},
        nodes=[
            DAGNode(
                "n0",
                "incubate",
                "incubate tube_A at RT overnight",
                duration_s=60.0,
                temp_c=None,
                reads_resources=("tube_A",),
                writes_resources=("tube_A",),
                topological_rank=0,
            ),
        ],
    )
    res_before = unit_rule.evaluate(uncanon)
    assert not res_before.passed and len(res_before.violations) == 2

    canon = unit_rule.canonicalize(uncanon)
    res_after = unit_rule.evaluate(canon)
    assert res_after.passed and res_after.score == 1.0
    assert canon.nodes[0].temp_c == 22.0
    assert canon.nodes[0].duration_s == 57_600.0

    # Safe concurrent shared-source stock draws within [0, capacity_nl] pass both Bernstein & Picard cuts
    safe_shared = build_reference_protocol_dags()[0]
    cert = FormalProtocolDAGVerifier().verify(safe_shared)
    assert cert.passed
    assert cert.bernstein_ok and cert.confluence_ok and cert.volume_safety_ok
    assert cert.volume_envelopes_nl["pcr_buf"]["min_nl"] == 410_000

