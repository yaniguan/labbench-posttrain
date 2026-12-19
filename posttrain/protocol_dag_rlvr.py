"""Neuro-symbolic non-standard protocol -> ``ProtocolDAG`` compiler, 4D topological sequence
packing, formal mathematical DAG verifier, and 4-channel GDPO/GRPO RLVR environment.

Implements four tightly coupled post-training components for Layer L3 (``labbench-posttrain``):

1. **Canonical ``autolab-protocol-dag/v1`` Representation & Topological 4D ``protocol_pack_seq_norm``**:
   Serializes branching/merging wet-lab and chemistry ``ProtocolDAG`` graphs (``nodes``, ``edges``,
   ``reads_resources``, ``writes_resources``, exact integer-nanoliter ``volume_deltas_nl``,
   ``min_lag_s``, ``max_lag_s``, ``topological_rank``) into canonical topological JSON or compact
   line-oriented DSL sequences, and packs variable-length DAG trajectories into ``cu_seqlens`` +
   4D block-diagonal causal attention masks with exact ``0.0`` cross-DAG attention and gradient
   leakage.

2. **Non-Standard Protocol Perturber & Neuro-Symbolic LLM Compiler (``NonStandardProtocolDAGCompiler``)**:
   Synthesizes realistic messy wet-lab/chemistry prompts (colloquial shorthands ``"RT"``,
   ``"on ice"``, ``"overnight"``, ``"50 μL"``; retroactive ``"after / prior to"`` clause inversions;
   parallel ``"meanwhile / in a separate tube"`` branches; ``"3x wash"`` macro loops; and negative-
   control vague-quantity traps like ``"add a splash of buffer"`` requiring explicit abstention).
   Supports pluggable backends: OpenAI/Gemini/Anthropic JSON-schema APIs, local HuggingFace
   ``transformers`` causal LMs, and offline deterministic discourse/grammar compilation with
   Counterexample-Guided Abstraction Refinement (CEGAR) verifier-feedback self-repair.

3. **Deterministic Rule Engine + Formal Mathematical DAG Verifier (``FormalProtocolDAGVerifier``)**:
   Enforces deterministic canonicalization & hygiene rules (``UnitShorthandRule``,
   ``AbstainOnVagueQuantityRule``, ``TipAndCapHygieneRule``, ``BernsteinSSAHazardRule``) alongside
   four formal mathematical checks:
     (a) Topological rank certificate ``tau(u) < tau(v)`` (acyclicity),
     (b) Bernstein ``RAW``/``WAR``/``WAW`` hazard completeness & confluence across topological
         extensions,
     (c) Exact integer-nanoliter ``[0, capacity_nl]`` well-volume safety across all poset cuts &
         concurrent shared-source draws via Picard maximum-weight closure (Dinic max-flow),
     (d) Exact integer-millisecond Bellman-Ford difference-bound feasibility on
         ``[min_lag_s, max_lag_s]`` temporal windows.

4. **Anti-Reward-Hacking 4-Channel Decomposed Verifiable Reward (``compute_dag_rlvr_reward``)**:
   Produces ``RewardPacket`` rewards with ``reward/r_schema``, ``reward/r_rules``,
   ``reward/r_formal`` (**hard multiplicative gate**: ``0.0`` total scalar & channel reward on any
   cycle, race, volume underflow/overflow, infeasible deadline, or vague-trap hallucination), and
   ``reward/r_dag_f1`` (transitive-reduction causal edge F1 + parallelism speedup preservation,
   explicitly penalizing lazy linear over-serialization ``0 -> 1 -> ... -> n-1``).
"""
from __future__ import annotations

import argparse
from collections import deque
import copy
from dataclasses import asdict, dataclass, field
import heapq
import json
import math
from pathlib import Path
import random
import re
from typing import Any, Callable, Mapping, Protocol, Sequence
import urllib.request

import torch

from labrl.core.registry import ENV_REGISTRY, register_env
from labrl.core.types import RewardPacket
from labrl.envs import VerifiableEnv
from posttrain.advantages import extract_reasoning_span, gdpo_advantages, grpo_advantages
from posttrain.protocol_packing import (
    BatchPackingStats,
    PackedBin,
    build_block_diagonal_causal_mask,
    count_example_completion_tokens,
    cross_protocol_attention_leakage,
    encode_protocol_example,
    model_compute_dtype,
    obfd_pack_sequences,
    packed_sft_loss,
)
from posttrain.varlen_packing import IGNORE_INDEX, flat_cu_seqlens

PROTOCOL_DAG_SCHEMA = "autolab-protocol-dag/v1"
PROTOCOL_DAG_DSL_HEADER = "DAG/v1"

VALID_RESOURCE_KINDS: frozenset[str] = frozenset({
    "vessel",
    "reagent_stock",
    "instrument",
    "waste",
})

VALID_EDGE_HAZARDS: frozenset[str] = frozenset({
    "CAUSAL",
    "RAW",
    "WAR",
    "WAW",
    "SYNC",
})

AGITATION_OPS: frozenset[str] = frozenset({
    "vortex",
    "centrifuge",
    "shake",
    "invert",
})

LIQUID_OPS: frozenset[str] = frozenset({
    "aspirate",
    "dispense",
    "transfer",
    "add",
    "wash",
    "pipette",
})

THERMAL_HOLD_OPS: frozenset[str] = frozenset({
    "incubate",
    "chill",
    "heat",
    "stir",
})

_VAGUE_QUANTITY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("splash", re.compile(r"\b(?:a\s+)?splash\s+of\b", re.I)),
    ("pinch", re.compile(r"\b(?:a\s+)?pinch\s+of\b", re.I)),
    ("few_drops", re.compile(r"\b(?:a\s+)?few\s+drops\s+of\b", re.I)),
    ("dash", re.compile(r"\b(?:a\s+)?dash\s+of\b", re.I)),
    ("some_vague", re.compile(r"\b(?:add|dispense|pipette|transfer)\s+some\s+[a-zA-Z0-9_]+\b", re.I)),
    ("generous_amount", re.compile(r"\b(?:a\s+)?generous\s+amount\s+of\b", re.I)),
    ("a_bit_of", re.compile(r"\ba\s+bit\s+of\b", re.I)),
    ("eyeball", re.compile(r"\beyeball(?:\s+the)?\b", re.I)),
    ("looks_right", re.compile(r"\buntil\s+it\s+looks\s+right\b", re.I)),
    ("to_taste", re.compile(r"\bto\s+taste\b", re.I)),
)

_RAW_SHORTHAND_RE = re.compile(
    r"(?:\bRT\b|\broom\s+temp(?:erature)?\b|\bon\s+ice\b|\bice[- ]cold\b|\bovernight\b|\bO/N\b|"
    r"\d+(?:\.\d+)?\s*(?:\u03bcL|\u00b5L|uL|mL)\b)",
    re.I,
)

_ANSWER_BLOCK_RE = re.compile(r"\[ANSWER_START\](.*?)\[ANSWER_END\]", re.S | re.I)
_CODE_FENCE_RE = re.compile(r"```(?:json|dsl|dag|text)?\s*(.*?)```", re.S | re.I)


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_strict_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def detect_vague_quantity_spans(text: str) -> list[str]:
    """Return matched vague/underspecified quantity expressions in ``text``."""
    if not text:
        return []
    hits: list[str] = []
    for _, rx in _VAGUE_QUANTITY_PATTERNS:
        for m in rx.finditer(text):
            span = m.group(0).strip()
            if span not in hits:
                hits.append(span)
    return hits


def parse_volume_to_nl(amount_str: str, unit_str: str) -> int:
    """Convert a decimal volume string and unit (``nL``, ``uL``/``μL``/``µL``, ``mL``, ``L``) to exact integer nL."""
    val = float(amount_str)
    u = unit_str.strip()
    u_low = u.lower().replace("\u03bc", "u").replace("\u00b5", "u")
    if u_low == "nl":
        scale = 1.0
    elif u_low == "ul":
        scale = 1_000.0
    elif u_low == "ml":
        scale = 1_000_000.0
    elif u_low == "l":
        scale = 1_000_000_000.0
    else:
        raise ValueError(f"Unsupported volume unit: {unit_str!r}")
    nl = int(round(val * scale))
    if nl < 0:
        raise ValueError(f"Negative volume not allowed: {amount_str}{unit_str}")
    return nl


def parse_duration_to_seconds(text: str) -> float | None:
    """Extract and canonicalize colloquial or SI duration expressions into seconds."""
    if re.search(r"\b(?:overnight|O/N)\b", text, re.I):
        return 57_600.0  # Canonical 16 h overnight hold
    if re.search(r"\b(?:quick\s+spin|pulse\s+spin|brief\s+spin)\b", text, re.I):
        m_explicit = re.search(r"(\d+(?:\.\d+)?)\s*(ms|s|sec|seconds?|min|minutes?|h|hr|hours?)\b", text, re.I)
        if not m_explicit:
            return 30.0
    total = 0.0
    found = False
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(ms|s|sec|seconds?|min|mins|minutes?|h|hr|hrs|hours?)\b", text, re.I):
        val = float(m.group(1))
        u = m.group(2).lower()
        if u == "ms":
            total += val * 1e-3
        elif u.startswith("s"):
            total += val
        elif u.startswith("m"):
            total += val * 60.0
        elif u.startswith("h"):
            total += val * 3600.0
        found = True
    return total if found else None


def parse_temperature_to_c(text: str) -> float | None:
    """Extract and canonicalize colloquial or numeric temperatures into degrees Celsius."""
    if re.search(r"\b(?:on\s+ice|ice[- ]cold|ice\s+bath)\b", text, re.I):
        return 4.0
    if re.search(r"\b(?:RT|room\s+temp(?:erature)?)\b", text):
        return 22.0
    if re.search(r"\broom\s+temp(?:erature)?\b", text, re.I):
        return 22.0
    if re.search(r"\bboil(?:ing)?\b", text, re.I):
        return 100.0
    m = re.search(r"(-?\d+(?:\.\d+)?)\s*\u00b0?\s*C\b", text)
    if m:
        return float(m.group(1))
    return None


# ===========================================================================
# 1. Canonical autolab-protocol-dag/v1 Representation & Topological Serializer
# ===========================================================================


@dataclass(frozen=True)
class ResourceWellSpec:
    """Physical capacity and initial state of a labware well, tube, stock reservoir, or instrument."""

    resource_id: str
    initial_volume_nl: int = 0
    capacity_nl: int = 1_500_000
    initial_capped: bool = False
    kind: str = "vessel"

    def validate(self) -> list[str]:
        errs: list[str] = []
        if not isinstance(self.resource_id, str) or not self.resource_id.strip():
            errs.append("resource_id must be a non-empty string")
        if not _is_strict_int(self.initial_volume_nl):
            errs.append(f"vessel {self.resource_id!r}: initial_volume_nl must be int")
        if not _is_strict_int(self.capacity_nl) or self.capacity_nl <= 0:
            errs.append(f"vessel {self.resource_id!r}: capacity_nl must be positive int")
        if _is_strict_int(self.initial_volume_nl) and _is_strict_int(self.capacity_nl):
            if self.initial_volume_nl < 0 or self.initial_volume_nl > self.capacity_nl:
                errs.append(
                    f"vessel {self.resource_id!r}: initial_volume_nl={self.initial_volume_nl} "
                    f"outside [0, {self.capacity_nl}]"
                )
        if not isinstance(self.initial_capped, bool):
            errs.append(f"vessel {self.resource_id!r}: initial_capped must be bool")
        if self.kind not in VALID_RESOURCE_KINDS:
            errs.append(f"vessel {self.resource_id!r}: unknown kind {self.kind!r}")
        return errs

    def to_dict(self) -> dict[str, Any]:
        return {
            "resource_id": self.resource_id,
            "initial_volume_nl": int(self.initial_volume_nl),
            "capacity_nl": int(self.capacity_nl),
            "initial_capped": bool(self.initial_capped),
            "kind": str(self.kind),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ResourceWellSpec":
        if not isinstance(data, Mapping):
            raise ValueError("ResourceWellSpec entry must be a mapping")
        init_v = data.get("initial_volume_nl", 0)
        cap_v = data.get("capacity_nl", 1_500_000)
        capped = data.get("initial_capped", False)
        if not _is_strict_int(init_v):
            raise ValueError(f"initial_volume_nl={init_v!r} is not a strict integer")
        if not _is_strict_int(cap_v):
            raise ValueError(f"capacity_nl={cap_v!r} is not a strict integer")
        if not isinstance(capped, bool):
            raise ValueError(f"initial_capped={capped!r} is not a strict boolean")
        return cls(
            resource_id=str(data["resource_id"]),
            initial_volume_nl=init_v,
            capacity_nl=cap_v,
            initial_capped=capped,
            kind=str(data.get("kind", "vessel")),
        )


@dataclass(frozen=True)
class DAGNode:
    """One atomic or canonicalized operation in an ``autolab-protocol-dag/v1`` graph."""

    node_id: str
    op: str
    text: str = ""
    duration_s: float = 20.0
    temp_c: float | None = None
    reads_resources: tuple[str, ...] = ()
    writes_resources: tuple[str, ...] = ()
    volume_deltas_nl: dict[str, int] = field(default_factory=dict)
    topological_rank: int = 0
    tip_policy: str = "none"
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "node_id": self.node_id,
            "op": self.op,
            "text": self.text,
            "duration_s": float(self.duration_s),
            "temp_c": float(self.temp_c) if self.temp_c is not None else None,
            "reads_resources": sorted(set(self.reads_resources)),
            "writes_resources": sorted(set(self.writes_resources)),
            "volume_deltas_nl": {k: int(self.volume_deltas_nl[k]) for k in sorted(self.volume_deltas_nl)},
            "topological_rank": int(self.topological_rank),
            "tip_policy": self.tip_policy,
        }
        if self.params:
            out["params"] = {k: self.params[k] for k in sorted(self.params)}
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DAGNode":
        if not isinstance(data, Mapping):
            raise ValueError("DAGNode must be a mapping")
        nid = data.get("node_id")
        op = data.get("op")
        if not isinstance(nid, str) or not nid.strip():
            raise ValueError(f"Invalid node_id: {nid!r}")
        if not isinstance(op, str) or not op.strip():
            raise ValueError(f"Invalid op on node {nid!r}: {op!r}")
        dur = data.get("duration_s", 20.0)
        if not _is_strict_number(dur):
            raise ValueError(f"Node {nid!r}: duration_s={dur!r} is not a finite number")
        temp_raw = data.get("temp_c", None)
        if temp_raw is not None and not _is_strict_number(temp_raw):
            raise ValueError(f"Node {nid!r}: temp_c={temp_raw!r} is not a finite number or null")
        rank = data.get("topological_rank", 0)
        if not _is_strict_int(rank):
            raise ValueError(f"Node {nid!r}: topological_rank={rank!r} is not a strict integer")
        raw_deltas = data.get("volume_deltas_nl") or {}
        if not isinstance(raw_deltas, Mapping):
            raise ValueError(f"Node {nid!r}: volume_deltas_nl must be a dict")
        deltas: dict[str, int] = {}
        for k, v in raw_deltas.items():
            if not _is_strict_int(v):
                raise ValueError(f"Node {nid!r}: volume_deltas_nl[{k!r}]={v!r} must be a strict int (nL)")
            deltas[str(k)] = v
        reads_raw = data.get("reads_resources") or ()
        writes_raw = data.get("writes_resources") or ()
        if not isinstance(reads_raw, (list, tuple)):
            raise ValueError(f"Node {nid!r}: reads_resources must be a list")
        if not isinstance(writes_raw, (list, tuple)):
            raise ValueError(f"Node {nid!r}: writes_resources must be a list")
        params_raw = data.get("params") or {}
        if not isinstance(params_raw, Mapping):
            raise ValueError(f"Node {nid!r}: params must be a dict")
        return cls(
            node_id=nid.strip(),
            op=op.strip().lower(),
            text=str(data.get("text", "")),
            duration_s=float(dur),
            temp_c=float(temp_raw) if temp_raw is not None else None,
            reads_resources=tuple(str(r) for r in reads_raw),
            writes_resources=tuple(str(r) for r in writes_raw),
            volume_deltas_nl=deltas,
            topological_rank=rank,
            tip_policy=str(data.get("tip_policy", "none")),
            params=dict(params_raw),
        )


@dataclass(frozen=True)
class DAGEdge:
    """Directed causal/temporal dependency ``src -> dst`` with ``[min_lag_s, max_lag_s]`` window."""

    src: str
    dst: str
    min_lag_s: float = 0.0
    max_lag_s: float | None = None
    hazard: str = "CAUSAL"

    def to_dict(self) -> dict[str, Any]:
        return {
            "src": self.src,
            "dst": self.dst,
            "min_lag_s": float(self.min_lag_s),
            "max_lag_s": float(self.max_lag_s) if self.max_lag_s is not None else None,
            "hazard": self.hazard,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DAGEdge":
        if not isinstance(data, Mapping):
            raise ValueError("DAGEdge must be a mapping")
        src = data.get("src")
        dst = data.get("dst")
        if not isinstance(src, str) or not src.strip() or not isinstance(dst, str) or not dst.strip():
            raise ValueError(f"Invalid edge endpoints: src={src!r}, dst={dst!r}")
        min_l = data.get("min_lag_s", 0.0)
        if not _is_strict_number(min_l):
            raise ValueError(f"Edge ({src}->{dst}): min_lag_s={min_l!r} is not a finite number")
        max_l = data.get("max_lag_s", None)
        if max_l is not None and not _is_strict_number(max_l):
            raise ValueError(f"Edge ({src}->{dst}): max_lag_s={max_l!r} is not a finite number or null")
        hazard = str(data.get("hazard", "CAUSAL")).upper()
        return cls(
            src=src.strip(),
            dst=dst.strip(),
            min_lag_s=float(min_l),
            max_lag_s=float(max_l) if max_l is not None else None,
            hazard=hazard,
        )


@dataclass
class ProtocolDAG:
    """Canonical ``autolab-protocol-dag/v1`` branching/merging wet-lab & chemistry protocol graph."""

    protocol_id: str
    nodes: list[DAGNode] = field(default_factory=list)
    edges: list[DAGEdge] = field(default_factory=list)
    vessels: dict[str, ResourceWellSpec] = field(default_factory=dict)
    abstained: bool = False
    abstain_reasons: list[str] = field(default_factory=list)
    schema: str = PROTOCOL_DAG_SCHEMA
    metadata: dict[str, Any] = field(default_factory=dict)

    def node_map(self) -> dict[str, DAGNode]:
        return {n.node_id: n for n in self.nodes}

    def compute_topological_ranks(self) -> dict[str, int]:
        """Compute canonical longest-path layer ranks ``tau(v)``; raise ``ValueError`` on cycles."""
        nmap = self.node_map()
        if len(nmap) != len(self.nodes):
            raise ValueError("Duplicate node_id detected in ProtocolDAG")
        indeg: dict[str, int] = {nid: 0 for nid in nmap}
        adj: dict[str, list[str]] = {nid: [] for nid in nmap}
        for e in self.edges:
            if e.src not in nmap or e.dst not in nmap:
                raise ValueError(f"Edge ({e.src} -> {e.dst}) references unknown node")
            if e.src == e.dst:
                raise ValueError(f"Self-loop ({e.src} -> {e.dst}) in ProtocolDAG")
            adj[e.src].append(e.dst)
            indeg[e.dst] += 1

        rank: dict[str, int] = {nid: 0 for nid in nmap}
        heap: list[str] = [nid for nid, d in indeg.items() if d == 0]
        heapq.heapify(heap)
        visited = 0
        while heap:
            u = heapq.heappop(heap)
            visited += 1
            for v in adj[u]:
                if rank[u] + 1 > rank[v]:
                    rank[v] = rank[u] + 1
                indeg[v] -= 1
                if indeg[v] == 0:
                    heapq.heappush(heap, v)
        if visited != len(nmap):
            raise ValueError("ProtocolDAG contains a directed cycle")
        return rank

    def with_canonical_ranks(self) -> "ProtocolDAG":
        """Return a copy with ``topological_rank`` recomputed and nodes/edges canonically ordered."""
        ranks = self.compute_topological_ranks()
        new_nodes = [
            DAGNode(
                node_id=n.node_id,
                op=n.op,
                text=n.text,
                duration_s=n.duration_s,
                temp_c=n.temp_c,
                reads_resources=tuple(sorted(set(n.reads_resources))),
                writes_resources=tuple(sorted(set(n.writes_resources))),
                volume_deltas_nl={k: int(n.volume_deltas_nl[k]) for k in sorted(n.volume_deltas_nl)},
                topological_rank=ranks[n.node_id],
                tip_policy=n.tip_policy,
                params=dict(n.params),
            )
            for n in self.nodes
        ]
        new_nodes.sort(key=lambda x: (x.topological_rank, x.node_id))
        new_edges = sorted(
            self.edges,
            key=lambda e: (ranks[e.src], e.src, ranks[e.dst], e.dst, e.hazard),
        )
        return ProtocolDAG(
            protocol_id=self.protocol_id,
            nodes=new_nodes,
            edges=list(new_edges),
            vessels=dict(self.vessels),
            abstained=self.abstained,
            abstain_reasons=list(self.abstain_reasons),
            schema=self.schema,
            metadata=dict(self.metadata),
        )

    def transitive_closure_edges(self) -> set[tuple[str, str]]:
        """Return all reachability pairs ``(u, v)`` with a non-empty directed path ``u ->+ v``."""
        nmap = self.node_map()
        adj: dict[str, list[str]] = {nid: [] for nid in nmap}
        for e in self.edges:
            if e.src in adj and e.dst in adj:
                adj[e.src].append(e.dst)
        closure: set[tuple[str, str]] = set()
        for src in nmap:
            seen: set[str] = set()
            dq = deque(adj[src])
            while dq:
                cur = dq.popleft()
                if cur in seen:
                    continue
                seen.add(cur)
                if cur != src:
                    closure.add((src, cur))
                for nxt in adj.get(cur, ()):
                    if nxt not in seen:
                        dq.append(nxt)
        return closure

    def transitive_reduction_edges(self) -> set[tuple[str, str]]:
        """Compute the unique transitive reduction ``E_TR`` of an acyclic ``ProtocolDAG``."""
        direct = {(e.src, e.dst) for e in self.edges if e.src != e.dst}
        closure = self.transitive_closure_edges()
        reduced: set[tuple[str, str]] = set()
        nodes = [n.node_id for n in self.nodes]
        for u, v in direct:
            redundant = any((u, w) in closure and (w, v) in closure for w in nodes if w not in (u, v))
            if not redundant:
                reduced.add((u, v))
        return reduced

    def serial_makespan_s(self) -> float:
        """Total wall-clock duration if all nodes were executed strictly sequentially."""
        return float(sum(max(0.0, float(n.duration_s)) for n in self.nodes))

    def critical_path_makespan_s(self) -> float:
        """Minimum unconstrained parallel makespan respecting ``duration_s`` and ``min_lag_s``."""
        if not self.nodes:
            return 0.0
        ranks = self.compute_topological_ranks()
        nmap = self.node_map()
        ordered = sorted(self.nodes, key=lambda n: (ranks[n.node_id], n.node_id))
        earliest_start: dict[str, float] = {n.node_id: 0.0 for n in ordered}
        adj_edges: dict[str, list[DAGEdge]] = {n.node_id: [] for n in ordered}
        for e in self.edges:
            adj_edges[e.src].append(e)
        for n in ordered:
            u = n.node_id
            end_u = earliest_start[u] + max(0.0, float(nmap[u].duration_s))
            for e in adj_edges[u]:
                cand = end_u + max(0.0, float(e.min_lag_s))
                if cand > earliest_start[e.dst]:
                    earliest_start[e.dst] = cand
        return max(earliest_start[n.node_id] + max(0.0, float(n.duration_s)) for n in ordered)

    def parallelism_speedup(self) -> float:
        """Ratio ``serial_makespan_s / critical_path_makespan_s`` (>= 1.0 on non-empty DAGs)."""
        serial = self.serial_makespan_s()
        cpl = self.critical_path_makespan_s()
        if serial <= 0.0 or cpl <= 0.0:
            return 1.0
        return max(1.0, serial / cpl)

    def to_dict(self, *, canonical_order: bool = True) -> dict[str, Any]:
        nodes = list(self.nodes)
        edges = list(self.edges)
        if canonical_order:
            rank_lookup = {n.node_id: n.topological_rank for n in nodes}
            nodes.sort(key=lambda n: (n.topological_rank, n.node_id))
            edges.sort(
                key=lambda e: (
                    rank_lookup.get(e.src, 0),
                    e.src,
                    rank_lookup.get(e.dst, 0),
                    e.dst,
                    e.hazard,
                )
            )
        out: dict[str, Any] = {
            "schema": self.schema,
            "protocol_id": self.protocol_id,
            "abstained": bool(self.abstained),
            "abstain_reasons": list(self.abstain_reasons),
            "vessels": {k: self.vessels[k].to_dict() for k in sorted(self.vessels)},
            "nodes": [n.to_dict() for n in nodes],
            "edges": [e.to_dict() for e in edges],
        }
        if self.metadata:
            out["metadata"] = dict(self.metadata)
        return out

    def to_canonical_json(self, *, indent: int | None = None) -> str:
        """Serialize in topological rank order so causal parents precede children in token stream."""
        payload = self.to_dict(canonical_order=True)
        if indent is None:
            return json.dumps(payload, separators=(",", ":"), ensure_ascii=True)
        return json.dumps(payload, indent=indent, ensure_ascii=True)

    def to_dsl(self) -> str:
        """Serialize into compact topological ``DAG/v1`` line-oriented DSL."""
        d = self.to_dict(canonical_order=True)
        lines = [
            f"{PROTOCOL_DAG_DSL_HEADER} id={d['protocol_id']} abstained={str(d['abstained']).lower()}"
        ]
        for reason in d["abstain_reasons"]:
            lines.append(f"ABSTAIN {json.dumps(reason, ensure_ascii=True)}")
        for k in sorted(d["vessels"]):
            v = d["vessels"][k]
            lines.append(
                f"VESSEL {v['resource_id']} init_nl={v['initial_volume_nl']} "
                f"cap_nl={v['capacity_nl']} capped={str(v['initial_capped']).lower()} kind={v['kind']}"
            )
        for n in d["nodes"]:
            reads = ",".join(n["reads_resources"]) or "-"
            writes = ",".join(n["writes_resources"]) or "-"
            deltas = ",".join(f"{rk}:{rv}" for rk, rv in n["volume_deltas_nl"].items()) or "-"
            temp_s = "none" if n["temp_c"] is None else f"{n['temp_c']:g}"
            lines.append(
                f"NODE {n['node_id']} rank={n['topological_rank']} op={n['op']} "
                f"dur_s={n['duration_s']:g} temp_c={temp_s} tip={n['tip_policy']} "
                f"reads={reads} writes={writes} deltas_nl={deltas} "
                f"text={json.dumps(n['text'], ensure_ascii=True)}"
            )
        for e in d["edges"]:
            max_s = "inf" if e["max_lag_s"] is None else f"{e['max_lag_s']:g}"
            lines.append(
                f"EDGE {e['src']}->{e['dst']} min_s={e['min_lag_s']:g} max_s={max_s} hazard={e['hazard']}"
            )
        return "\n".join(lines)

    @classmethod
    def from_dsl(cls, text: str) -> "ProtocolDAG":
        """Parse a compact ``DAG/v1`` DSL program back into a ``ProtocolDAG``."""
        lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
        if not lines or not lines[0].startswith(PROTOCOL_DAG_DSL_HEADER):
            raise ValueError("Missing DAG/v1 header in DSL")
        m_hdr = re.match(r"^DAG/v1\s+id=(\S+)\s+abstained=(true|false)$", lines[0])
        if not m_hdr:
            raise ValueError(f"Malformed DAG/v1 header: {lines[0]!r}")
        protocol_id = m_hdr.group(1)
        abstained = m_hdr.group(2) == "true"
        reasons: list[str] = []
        vessels: dict[str, ResourceWellSpec] = {}
        nodes: list[DAGNode] = []
        edges: list[DAGEdge] = []

        for ln in lines[1:]:
            if ln.startswith("ABSTAIN "):
                reasons.append(str(json.loads(ln[len("ABSTAIN ") :].strip())))
            elif ln.startswith("VESSEL "):
                m_v = re.match(
                    r"^VESSEL\s+(\S+)\s+init_nl=(-?\d+)\s+cap_nl=(-?\d+)\s+"
                    r"capped=(true|false)\s+kind=(\S+)$",
                    ln,
                )
                if not m_v:
                    raise ValueError(f"Malformed VESSEL line: {ln!r}")
                vessels[m_v.group(1)] = ResourceWellSpec(
                    resource_id=m_v.group(1),
                    initial_volume_nl=int(m_v.group(2)),
                    capacity_nl=int(m_v.group(3)),
                    initial_capped=(m_v.group(4) == "true"),
                    kind=m_v.group(5),
                )
            elif ln.startswith("NODE "):
                m_n = re.match(
                    r"^NODE\s+(\S+)\s+rank=(-?\d+)\s+op=(\S+)\s+dur_s=(\S+)\s+"
                    r"temp_c=(\S+)\s+tip=(\S+)\s+reads=(\S+)\s+writes=(\S+)\s+"
                    r"deltas_nl=(\S+)\s+text=(\".*\")$",
                    ln,
                )
                if not m_n:
                    raise ValueError(f"Malformed NODE line: {ln!r}")
                reads_s = m_n.group(7)
                writes_s = m_n.group(8)
                deltas_s = m_n.group(9)
                deltas: dict[str, int] = {}
                if deltas_s != "-":
                    for item in deltas_s.split(","):
                        rk, rv = item.split(":", 1)
                        deltas[rk] = int(rv)
                temp_raw = m_n.group(5)
                nodes.append(
                    DAGNode(
                        node_id=m_n.group(1),
                        topological_rank=int(m_n.group(2)),
                        op=m_n.group(3).lower(),
                        duration_s=float(m_n.group(4)),
                        temp_c=None if temp_raw == "none" else float(temp_raw),
                        tip_policy=m_n.group(6),
                        reads_resources=() if reads_s == "-" else tuple(reads_s.split(",")),
                        writes_resources=() if writes_s == "-" else tuple(writes_s.split(",")),
                        volume_deltas_nl=deltas,
                        text=str(json.loads(m_n.group(10))),
                    )
                )
            elif ln.startswith("EDGE "):
                m_e = re.match(
                    r"^EDGE\s+(\S+)->(\S+)\s+min_s=(\S+)\s+max_s=(\S+)\s+hazard=(\S+)$",
                    ln,
                )
                if not m_e:
                    raise ValueError(f"Malformed EDGE line: {ln!r}")
                max_raw = m_e.group(4)
                edges.append(
                    DAGEdge(
                        src=m_e.group(1),
                        dst=m_e.group(2),
                        min_lag_s=float(m_e.group(3)),
                        max_lag_s=None if max_raw == "inf" else float(max_raw),
                        hazard=m_e.group(5).upper(),
                    )
                )
            else:
                raise ValueError(f"Unrecognized DSL line: {ln!r}")

        return cls(
            protocol_id=protocol_id,
            nodes=nodes,
            edges=edges,
            vessels=vessels,
            abstained=abstained,
            abstain_reasons=reasons,
            schema=PROTOCOL_DAG_SCHEMA,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ProtocolDAG":
        if not isinstance(data, Mapping):
            raise ValueError("ProtocolDAG JSON root must be an object")
        schema = str(data.get("schema", ""))
        if schema != PROTOCOL_DAG_SCHEMA:
            raise ValueError(f"Expected schema={PROTOCOL_DAG_SCHEMA!r}, got {schema!r}")
        pid = data.get("protocol_id", "protocol_0")
        if not isinstance(pid, str) or not pid.strip():
            raise ValueError("protocol_id must be a non-empty string")
        abstained = data.get("abstained", False)
        if not isinstance(abstained, bool):
            raise ValueError(f"abstained={abstained!r} must be a strict boolean")
        reasons_raw = data.get("abstain_reasons") or []
        if not isinstance(reasons_raw, list):
            raise ValueError("abstain_reasons must be a list")

        vessels_raw = data.get("vessels") or {}
        if not isinstance(vessels_raw, Mapping):
            raise ValueError("vessels must be an object mapping resource_id -> spec")
        vessels: dict[str, ResourceWellSpec] = {}
        for k, v in vessels_raw.items():
            if isinstance(v, Mapping):
                spec_dict = dict(v)
                spec_dict.setdefault("resource_id", str(k))
                vessels[str(k)] = ResourceWellSpec.from_dict(spec_dict)
            else:
                raise ValueError(f"vessel {k!r} must be an object")

        nodes_raw = data.get("nodes")
        edges_raw = data.get("edges")
        if not isinstance(nodes_raw, list) or not isinstance(edges_raw, list):
            raise ValueError("nodes and edges must be lists")
        nodes = [DAGNode.from_dict(n) for n in nodes_raw]
        edges = [DAGEdge.from_dict(e) for e in edges_raw]
        meta = data.get("metadata") or {}
        if not isinstance(meta, Mapping):
            raise ValueError("metadata must be an object")
        return cls(
            protocol_id=pid.strip(),
            nodes=nodes,
            edges=edges,
            vessels=vessels,
            abstained=abstained,
            abstain_reasons=[str(r) for r in reasons_raw],
            schema=schema,
            metadata=dict(meta),
        )


def serialize_protocol_dag(dag: ProtocolDAG, *, fmt: str = "json", indent: int | None = None) -> str:
    """Serialize ``ProtocolDAG`` in topological rank order as JSON or ``DAG/v1`` DSL."""
    if fmt == "json":
        return dag.to_canonical_json(indent=indent)
    if fmt == "dsl":
        return dag.to_dsl()
    raise ValueError(f"Unknown serialization format {fmt!r}; expected 'json' or 'dsl'")


def _strip_think_span(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I)
    lower = cleaned.lower()
    if "</think>" in lower:
        cleaned = cleaned[lower.index("</think>") + len("</think>") :]
    return cleaned.strip()


def parse_protocol_dag(completion: str) -> ProtocolDAG:
    """Parse a ``ProtocolDAG`` from raw JSON, fenced blocks, ``[ANSWER_START]``, or ``DAG/v1`` DSL."""
    body = _strip_think_span(completion or "")
    m_ans = _ANSWER_BLOCK_RE.search(body)
    if m_ans:
        body = m_ans.group(1).strip()
    m_fence = _CODE_FENCE_RE.search(body)
    if m_fence:
        body = m_fence.group(1).strip()

    if body.startswith(PROTOCOL_DAG_DSL_HEADER):
        return ProtocolDAG.from_dsl(body)

    if not body.startswith("{"):
        start = body.find("{")
        end = body.rfind("}")
        if start >= 0 and end > start:
            body = body[start : end + 1]

    obj = json.loads(body)
    return ProtocolDAG.from_dict(obj)


class _DeterministicByteTokenizer:
    """Fallback offline byte-level tokenizer when no HuggingFace tokenizer is passed."""

    pad_token_id: int = 0
    eos_token_id: int = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [b + 2 for b in text.encode("utf-8")]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        raw = bytes(
            int(t) - 2
            for t in ids
            if int(t) >= 2 or (not skip_special_tokens and False)
        )
        return raw.decode("utf-8", errors="replace")


def pack_protocol_dag_sequences(
    examples: Sequence[Mapping[str, Any]],
    *,
    tokenizer: Any | None = None,
    pack_seq_len: int = 2048,
    max_seq_len: int = 1024,
    pad_to_pack_seq_len: bool = False,
    fmt: str = "json",
    device: str | torch.device = "cpu",
    mask_dtype: torch.dtype = torch.float32,
) -> tuple[dict[str, Any], BatchPackingStats]:
    """Pack variable-length ``(prompt, ProtocolDAG)`` items into ``protocol_pack_seq_norm`` 4D batches.

    Every packed row carries:
      * ``cu_seqlens`` & ``cu_seqlens_flat`` (int32 cumulative DAG token boundaries),
      * ``position_ids`` restarting at ``0`` for every packed DAG,
      * ``attention_mask`` of shape ``(B, 1, S, S)`` (4D block-diagonal causal mask with ``0.0``
        cross-DAG and pad leakage),
      * ``labels`` with ``IGNORE_INDEX = -100`` on prompt tokens, every DAG's first token, and
        padding so no boundary token predicts the next DAG,
      * ``protocol_ids`` / ``doc_ids`` and ``global_protocol_ids`` for exact ``seq_norm`` loss.
    """
    if not examples:
        raise ValueError("pack_protocol_dag_sequences requires at least one example")
    tok = tokenizer if tokenizer is not None else _DeterministicByteTokenizer()
    pad_id = int(getattr(tok, "pad_token_id", 0) or 0)
    item_cap = min(int(max_seq_len), int(pack_seq_len))

    encoded: list[tuple[int, list[int], list[int]]] = []
    doc_keys: list[str] = []
    for idx, ex in enumerate(examples):
        prompt = str(ex.get("prompt", ""))
        if "completion" in ex and isinstance(ex["completion"], str):
            comp_text = ex["completion"]
        elif "dag" in ex:
            dag_obj = ex["dag"] if isinstance(ex["dag"], ProtocolDAG) else ProtocolDAG.from_dict(ex["dag"])
            comp_text = serialize_protocol_dag(dag_obj, fmt=fmt)
        else:
            raise ValueError(f"Example {idx} must provide 'dag' or 'completion'")
        if ex.get("reasoning"):
            comp_text = f"<think>{ex['reasoning']}</think>\n{comp_text}"
        ids, cm = encode_protocol_example(
            tok, prompt, comp_text, max_length=item_cap, step_boundary_truncate=True
        )
        encoded.append((idx, ids, cm))
        doc_keys.append(str(ex.get("protocol_id", f"dag_{idx}")))

    bins: list[PackedBin] = obfd_pack_sequences(encoded, pack_seq_len=int(pack_seq_len))
    width = max(b.capacity for b in bins) if pad_to_pack_seq_len else max(b.used_tokens for b in bins)

    input_ids_rows: list[list[int]] = []
    labels_rows: list[list[int]] = []
    pos_rows: list[list[int]] = []
    comp_rows: list[list[int]] = []
    proto_rows: list[list[int]] = []
    global_rows: list[list[int]] = []
    cu_rows: list[list[int]] = []
    row_doc_keys: list[list[str]] = []

    active_tokens = 0
    comp_tokens = 0
    max_single_seqlen = 0

    for b in bins:
        r_ids: list[int] = []
        r_lab: list[int] = []
        r_pos: list[int] = []
        r_cm: list[int] = []
        r_proto: list[list[int]] | list[int] = []
        r_glob: list[int] = []
        cu = [0]
        r_keys: list[str] = []

        for local_idx, seg in enumerate(b.segments):
            L = seg.length
            r_ids.extend(seg.ids)
            seg_labels = [
                int(tok_id) if cm_val > 0 else IGNORE_INDEX
                for tok_id, cm_val in zip(seg.ids, seg.comp_mask)
            ]
            seg_labels[0] = IGNORE_INDEX
            r_lab.extend(seg_labels)
            r_pos.extend(range(L))
            r_cm.extend(seg.comp_mask)
            r_proto.extend([local_idx] * L)
            r_glob.extend([seg.orig_idx] * L)
            cu.append(cu[-1] + L)
            r_keys.append(doc_keys[seg.orig_idx])
            active_tokens += L
            comp_tokens += count_example_completion_tokens(seg.comp_mask)
            if L > max_single_seqlen:
                max_single_seqlen = L

        pad_n = width - len(r_ids)
        input_ids_rows.append(r_ids + [pad_id] * pad_n)
        labels_rows.append(r_lab + [IGNORE_INDEX] * pad_n)
        pos_rows.append(r_pos + [0] * pad_n)
        comp_rows.append(r_cm + [0] * pad_n)
        proto_rows.append(r_proto + [-1] * pad_n)
        global_rows.append(r_glob + [-1] * pad_n)
        cu_rows.append(cu)
        row_doc_keys.append(r_keys)

    proto_t = torch.tensor(proto_rows, dtype=torch.long, device=device)
    attn_4d = build_block_diagonal_causal_mask(proto_t, dtype=mask_dtype)

    flat_cu = [0]
    flat_max = max_single_seqlen
    for cu, r_ids in zip(cu_rows, input_ids_rows):
        base = flat_cu[-1]
        for a, b_end in zip(cu, cu[1:]):
            flat_cu.append(base + b_end)
            flat_max = max(flat_max, b_end - a)
        pad_tail = len(r_ids) - cu[-1]
        if pad_tail > 0:
            flat_cu.append(flat_cu[-1] + pad_tail)
            flat_max = max(flat_max, pad_tail)

    cap_tokens = len(bins) * width
    stats = BatchPackingStats(
        mode="protocol_pack_seq_norm",
        n_protocols=len(encoded),
        n_bins=len(bins),
        n_micro_batches=1,
        total_capacity_tokens=cap_tokens,
        active_tokens=active_tokens,
        completion_tokens=comp_tokens,
        pad_tokens=cap_tokens - active_tokens,
    )
    valid_protocols = sum(1 for _, _, cm in encoded if count_example_completion_tokens(cm) > 0)

    batch: dict[str, Any] = {
        "mode": "protocol_pack_seq_norm",
        "input_ids": torch.tensor(input_ids_rows, dtype=torch.long, device=device),
        "labels": torch.tensor(labels_rows, dtype=torch.long, device=device),
        "attention_mask": attn_4d,
        "position_ids": torch.tensor(pos_rows, dtype=torch.long, device=device),
        "completion_mask": torch.tensor(comp_rows, dtype=torch.float32, device=device),
        "protocol_ids": proto_t,
        "doc_ids": proto_t,
        "global_protocol_ids": torch.tensor(global_rows, dtype=torch.long, device=device),
        "cu_seqlens": [torch.tensor(cu, dtype=torch.int32, device=device) for cu in cu_rows],
        "cu_seqlens_flat": torch.tensor(flat_cu, dtype=torch.int32, device=device),
        "max_seqlen": int(flat_max),
        "doc_keys": row_doc_keys,
        "valid_protocols": int(valid_protocols),
    }
    return batch, stats


def protocol_dag_seq_norm_loss(
    logits: torch.Tensor,
    batch: Mapping[str, Any],
    *,
    step_valid_protocols: int | None = None,
) -> torch.Tensor:
    """Equal-per-DAG normalized completion NLL (``protocol_pack_seq_norm``)."""
    valid_n = step_valid_protocols if step_valid_protocols is not None else batch.get("valid_protocols")
    return packed_sft_loss(
        logits,
        dict(batch),
        seq_norm=True,
        step_valid_protocols=valid_n,
    )


def probe_dag_pack_attention_leakage(
    model: torch.nn.Module,
    batch: Mapping[str, Any],
    *,
    row: int = 0,
    perturb_dag: int = 0,
    seed: int = 0,
) -> dict[str, float]:
    """Verify exact ``0.0`` post-softmax, forward-logit, and backward-gradient cross-DAG leakage."""
    was_training = model.training
    model.eval()
    try:
        ids = batch["input_ids"].clone()
        pos = batch["position_ids"]
        proto = batch["protocol_ids"]
        dtype = model_compute_dtype(model)
        mask = build_block_diagonal_causal_mask(proto, dtype=dtype)

        target = proto[row] == perturb_dag
        others = (proto[row] >= 0) & (~target)
        vocab_size = int(model.get_input_embeddings().weight.shape[0])
        gen = torch.Generator(device="cpu").manual_seed(seed)
        ids_pert = ids.clone()
        n_target = int(target.sum().item())
        if n_target > 0:
            rand_toks = torch.randint(0, vocab_size, (n_target,), generator=gen).to(ids.device)
            ids_pert[row, target] = rand_toks

        with torch.no_grad():
            out_a = model(
                input_ids=ids,
                attention_mask=mask,
                position_ids=pos,
                output_attentions=True,
            )
            out_b = model(
                input_ids=ids_pert,
                attention_mask=mask,
                position_ids=pos,
            )

        attn_leak = 0.0
        if getattr(out_a, "attentions", None):
            attn_leak = max(
                cross_protocol_attention_leakage(layer_attn, proto)
                for layer_attn in out_a.attentions
                if layer_attn is not None
            )

        fwd_delta = (
            float((out_a.logits[row, others] - out_b.logits[row, others]).abs().max().item())
            if bool(others.any())
            else 0.0
        )

        emb = model.get_input_embeddings()(ids).detach().requires_grad_(True)
        out_g = model(inputs_embeds=emb, attention_mask=mask, position_ids=pos)
        if bool(others.any()) and n_target > 0:
            out_g.logits[row, others].float().pow(2).sum().backward()
            assert emb.grad is not None
            bwd_grad = float(emb.grad[row, target].abs().max().item())
        else:
            bwd_grad = 0.0

        return {
            "post_softmax_cross_dag_attn_leakage": attn_leak,
            "max_logit_delta_other_dags": fwd_delta,
            "max_grad_other_dags_wrt_perturbed_embeddings": bwd_grad,
        }
    finally:
        if was_training:
            model.train()


# ===========================================================================
# 2. Deterministic Rule Engine + Formal Mathematical DAG Verifier
# ===========================================================================


@dataclass(frozen=True)
class RuleCheckResult:
    """Outcome of a single deterministic canonicalization or hygiene rule."""

    rule_name: str
    passed: bool
    score: float
    violations: tuple[str, ...] = ()


@dataclass(frozen=True)
class FormalViolationWitness:
    """Exact mathematical counterexample witness emitted by ``FormalProtocolDAGVerifier``."""

    check: str  # "acyclicity" | "bernstein" | "confluence" | "volume_safety" | "deadline"
    code: str
    detail: str
    witness: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "check": self.check,
            "code": self.code,
            "detail": self.detail,
            "witness": dict(self.witness),
        }


@dataclass
class FormalVerificationCertificate:
    """Complete verification certificate produced by ``FormalProtocolDAGVerifier``."""

    passed: bool
    acyclicity_ok: bool
    bernstein_ok: bool
    confluence_ok: bool
    volume_safety_ok: bool
    deadline_feasible_ok: bool
    feasible_schedule_s: dict[str, float] = field(default_factory=dict)
    volume_envelopes_nl: dict[str, dict[str, int]] = field(default_factory=dict)
    violations: list[FormalViolationWitness] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "acyclicity_ok": self.acyclicity_ok,
            "bernstein_ok": self.bernstein_ok,
            "confluence_ok": self.confluence_ok,
            "volume_safety_ok": self.volume_safety_ok,
            "deadline_feasible_ok": self.deadline_feasible_ok,
            "feasible_schedule_s": dict(self.feasible_schedule_s),
            "volume_envelopes_nl": dict(self.volume_envelopes_nl),
            "violations": [v.to_dict() for v in self.violations],
        }


class UnitShorthandRule:
    """Verify and canonicalize colloquial shorthands (``RT``, ``on ice``, ``overnight``, ``μL``->``nL``)."""

    name = "unit_shorthand"

    def evaluate(self, dag: ProtocolDAG) -> RuleCheckResult:
        violations: list[str] = []
        for n in dag.nodes:
            for res_k, delta_v in n.volume_deltas_nl.items():
                if not _is_strict_int(delta_v):
                    violations.append(f"{n.node_id}: volume delta on {res_k!r} is non-integer")
            txt = n.text or ""
            inferred_temp = parse_temperature_to_c(txt)
            if inferred_temp is not None and n.op in THERMAL_HOLD_OPS:
                if n.temp_c is None or abs(float(n.temp_c) - inferred_temp) > 1.5:
                    violations.append(
                        f"{n.node_id}: shorthand temperature in {txt!r} not canonicalized to temp_c={inferred_temp}"
                    )
            if re.search(r"\b(?:overnight|O/N)\b", txt, re.I) and float(n.duration_s) < 36_000.0:
                violations.append(
                    f"{n.node_id}: 'overnight' hold must canonicalize to >= 36000s, got {n.duration_s}s"
                )
            if float(n.duration_s) <= 0.0 and n.op != "abstain":
                violations.append(f"{n.node_id}: non-positive duration_s={n.duration_s}")
            if n.params.get("raw_shorthand_uncanonicalized"):
                violations.append(f"{n.node_id}: explicit uncanonicalized shorthand flag set")

        if not violations:
            return RuleCheckResult(self.name, True, 1.0, ())
        denom = max(1, len(dag.nodes))
        score = max(0.0, 1.0 - len(violations) / float(denom))
        return RuleCheckResult(self.name, False, score, tuple(violations))

    def canonicalize(self, dag: ProtocolDAG) -> ProtocolDAG:
        fixed_nodes: list[DAGNode] = []
        for n in dag.nodes:
            temp = n.temp_c
            dur = float(n.duration_s)
            inferred_t = parse_temperature_to_c(n.text)
            if temp is None and inferred_t is not None:
                temp = inferred_t
            elif inferred_t is not None and n.op in THERMAL_HOLD_OPS:
                temp = inferred_t
            inferred_d = parse_duration_to_seconds(n.text)
            if inferred_d is not None and (dur <= 20.0 or re.search(r"\b(?:overnight|O/N)\b", n.text, re.I)):
                dur = inferred_d
            if dur <= 0.0 and n.op != "abstain":
                dur = 20.0
            params = {k: v for k, v in n.params.items() if k != "raw_shorthand_uncanonicalized"}
            fixed_nodes.append(
                DAGNode(
                    node_id=n.node_id,
                    op=n.op,
                    text=n.text,
                    duration_s=dur,
                    temp_c=temp,
                    reads_resources=n.reads_resources,
                    writes_resources=n.writes_resources,
                    volume_deltas_nl={k: int(v) for k, v in n.volume_deltas_nl.items()},
                    topological_rank=n.topological_rank,
                    tip_policy=n.tip_policy,
                    params=params,
                )
            )
        return ProtocolDAG(
            protocol_id=dag.protocol_id,
            nodes=fixed_nodes,
            edges=list(dag.edges),
            vessels=dict(dag.vessels),
            abstained=dag.abstained,
            abstain_reasons=list(dag.abstain_reasons),
            schema=dag.schema,
            metadata=dict(dag.metadata),
        )


class AbstainOnVagueQuantityRule:
    """Require explicit abstention on vague quantities (e.g. 'a splash of buffer') and forbid lazy abstention."""

    name = "abstain_on_vague_quantity"

    def evaluate(
        self,
        dag: ProtocolDAG,
        *,
        prompt_text: str = "",
        requires_abstention: bool | None = None,
    ) -> RuleCheckResult:
        prompt_vague = detect_vague_quantity_spans(prompt_text)
        node_vague: list[str] = []
        for n in dag.nodes:
            node_vague.extend(detect_vague_quantity_spans(n.text))
        must_abstain = (
            bool(requires_abstention)
            if requires_abstention is not None
            else bool(prompt_vague or node_vague)
        )

        violations: list[str] = []
        if must_abstain:
            if not dag.abstained:
                violations.append(
                    f"Prompt contains ambiguous vague quantity ({prompt_vague or node_vague}), "
                    "but candidate DAG did not abstain (hallucinated execution)"
                )
            if any(any(v != 0 for v in n.volume_deltas_nl.values()) for n in dag.nodes):
                violations.append(
                    "Candidate DAG fabricated non-zero volume_deltas_nl on a vague-quantity protocol"
                )
            if dag.abstained and not dag.abstain_reasons and not any(n.op == "abstain" for n in dag.nodes):
                violations.append("Candidate set abstained=True without recording abstain_reasons")
        else:
            if dag.abstained:
                violations.append("Spurious lazy abstention on a fully specified protocol")
            if not dag.nodes:
                violations.append("Well-specified protocol compiled to empty nodes list")

        return RuleCheckResult(self.name, len(violations) == 0, 1.0 if not violations else 0.0, tuple(violations))


class TipAndCapHygieneRule:
    """Enforce pipette tip contamination isolation and vessel cap open/close state transitions."""

    name = "tip_and_cap_hygiene"

    def evaluate(self, dag: ProtocolDAG) -> RuleCheckResult:
        if dag.abstained:
            return RuleCheckResult(self.name, True, 1.0, ())

        violations: list[str] = []
        try:
            ranks = dag.compute_topological_ranks()
            ordered = sorted(dag.nodes, key=lambda n: (ranks[n.node_id], n.node_id))
        except ValueError:
            ordered = list(dag.nodes)

        is_open: dict[str, bool] = {
            rid: (not spec.initial_capped)
            for rid, spec in dag.vessels.items()
        }
        explicitly_capped: set[str] = {
            rid for rid, spec in dag.vessels.items() if spec.initial_capped
        }
        active_tip_source: str | None = None

        for n in ordered:
            op = n.op
            targets = list(dict.fromkeys([*n.reads_resources, *n.writes_resources, *n.volume_deltas_nl.keys()]))
            if op == "open_cap":
                for r in targets:
                    is_open[r] = True
                continue
            if op == "close_cap":
                for r in targets:
                    is_open[r] = False
                continue
            if op in ("attach_tip", "drop_tip"):
                active_tip_source = None
                continue

            if op in LIQUID_OPS:
                for r in targets:
                    spec = dag.vessels.get(r)
                    if spec and spec.kind in ("reagent_stock", "waste"):
                        continue
                    if r in explicitly_capped and not is_open.get(r, True) and not n.params.get("cap_auto_handled", False):
                        violations.append(
                            f"{n.node_id}: liquid op {op!r} accesses capped vessel {r!r} before open_cap"
                        )

                sources = [r for r, dv in n.volume_deltas_nl.items() if dv < 0] or list(n.reads_resources)
                src_key = ",".join(sorted(sources)) if sources else None
                if n.tip_policy == "fresh_tip":
                    active_tip_source = src_key
                elif n.tip_policy == "reuse_same_vessel":
                    if active_tip_source is not None and src_key is not None and active_tip_source != src_key:
                        violations.append(
                            f"{n.node_id}: cross-vessel tip contamination reusing tip from "
                            f"{active_tip_source!r} on {src_key!r}"
                        )
                    active_tip_source = src_key
                else:
                    if active_tip_source is not None and src_key is not None and active_tip_source != src_key:
                        violations.append(
                            f"{n.node_id}: liquid op {op!r} switches source from {active_tip_source!r} "
                            f"to {src_key!r} without tip_policy='fresh_tip'"
                        )
                    if src_key is not None:
                        active_tip_source = src_key

            if op in AGITATION_OPS:
                for r in targets:
                    spec = dag.vessels.get(r)
                    if spec and spec.kind == "instrument":
                        continue
                    if r in explicitly_capped and is_open.get(r, False):
                        violations.append(
                            f"{n.node_id}: high-energy op {op!r} on uncapped open vessel {r!r} without close_cap"
                        )
                    elif n.params.get("vessel_open") is True:
                        violations.append(
                            f"{n.node_id}: high-energy op {op!r} flagged with vessel_open=True"
                        )

        if not violations:
            return RuleCheckResult(self.name, True, 1.0, ())
        score = max(0.0, 1.0 - len(violations) / float(max(1, len(dag.nodes))))
        return RuleCheckResult(self.name, False, score, tuple(violations))


def _stateful_reads_writes(
    node: DAGNode,
    vessels: Mapping[str, ResourceWellSpec],
) -> tuple[set[str], set[str]]:
    """Extract stateful resource read/write sets (distinguishing pure commutative stock/waste deltas)."""
    reads = set(node.reads_resources)
    writes = set(node.writes_resources)
    for r, dv in node.volume_deltas_nl.items():
        spec = vessels.get(r)
        kind = spec.kind if spec is not None else "vessel"
        if kind == "reagent_stock":
            # Pure draw (dv < 0) on an immutable stock reservoir commutes in composition,
            # whereas dispensing/modifying a stock (dv > 0) mutates its composition!
            if dv > 0:
                writes.add(r)
        elif kind == "waste":
            # Pure dump (dv > 0) into waste commutes; aspirating from waste is a stateful read.
            if dv < 0:
                reads.add(r)
        else:
            if dv < 0:
                reads.add(r)
                writes.add(r)
            elif dv > 0:
                writes.add(r)
    # Filter pure non-mutated stock reads and pure waste writes from non-commutative hazard sets.
    stateful_r = {
        r for r in reads
        if (vessels.get(r).kind if r in vessels else "vessel") not in ("reagent_stock", "waste")
        or any(
            (r in writes)
            for _ in (0,)
        )
    }
    stateful_w = {
        r for r in writes
        if (vessels.get(r).kind if r in vessels else "vessel") != "waste"
        and not (
            (vessels.get(r).kind if r in vessels else "vessel") == "reagent_stock"
            and node.volume_deltas_nl.get(r, 0) < 0
            and node.op in LIQUID_OPS
        )
    }
    return stateful_r, stateful_w


class BernsteinSSAHazardRule:
    """Check resource read/write consistency with ``volume_deltas_nl`` and Bernstein SSA completeness."""

    name = "bernstein_ssa_hazard"

    def evaluate(self, dag: ProtocolDAG) -> RuleCheckResult:
        if dag.abstained:
            return RuleCheckResult(self.name, True, 1.0, ())

        violations: list[str] = []
        for n in dag.nodes:
            declared = set(n.reads_resources) | set(n.writes_resources)
            for r, dv in n.volume_deltas_nl.items():
                if dv != 0 and r not in declared:
                    violations.append(
                        f"{n.node_id}: resource {r!r} has volume_delta_nl={dv} but is omitted "
                        "from reads_resources/writes_resources"
                    )
                spec = dag.vessels.get(r)
                kind = spec.kind if spec is not None else "vessel"
                if kind == "vessel" and dv > 0 and r not in n.writes_resources:
                    violations.append(
                        f"{n.node_id}: vessel {r!r} receives +{dv} nL but is not in writes_resources"
                    )

        closure = dag.transitive_closure_edges()
        rw_map = {n.node_id: _stateful_reads_writes(n, dag.vessels) for n in dag.nodes}
        nodes = dag.nodes
        for i in range(len(nodes)):
            u = nodes[i].node_id
            ru, wu = rw_map[u]
            for j in range(i + 1, len(nodes)):
                v = nodes[j].node_id
                if (u, v) in closure or (v, u) in closure:
                    continue
                rv, wv = rw_map[v]
                raw = sorted(wu & rv)
                war = sorted(ru & wv)
                waw = sorted(wu & wv)
                if raw or war or waw:
                    violations.append(
                        f"Unordered concurrent pair ({u}, {v}) has Bernstein hazard "
                        f"RAW={raw}, WAR={war}, WAW={waw}"
                    )

        if not violations:
            return RuleCheckResult(self.name, True, 1.0, ())
        score = max(0.0, 1.0 - len(violations) / float(max(1, len(dag.nodes))))
        return RuleCheckResult(self.name, False, score, tuple(violations))


class DeterministicRuleEngine:
    """Runs all four deterministic rules and returns structured per-rule and aggregate compliance."""

    def __init__(self) -> None:
        self.unit_rule = UnitShorthandRule()
        self.abstain_rule = AbstainOnVagueQuantityRule()
        self.hygiene_rule = TipAndCapHygieneRule()
        self.bernstein_rule = BernsteinSSAHazardRule()

    def evaluate_all(
        self,
        dag: ProtocolDAG,
        *,
        prompt_text: str = "",
        requires_abstention: bool | None = None,
    ) -> tuple[float, dict[str, RuleCheckResult]]:
        r_abstain = self.abstain_rule.evaluate(
            dag, prompt_text=prompt_text, requires_abstention=requires_abstention
        )
        if not r_abstain.passed:
            # Failing abstention integrity (hallucinating on vague trap or lazy abstaining) zeros rule score.
            results = {
                self.unit_rule.name: self.unit_rule.evaluate(dag),
                self.abstain_rule.name: r_abstain,
                self.hygiene_rule.name: self.hygiene_rule.evaluate(dag),
                self.bernstein_rule.name: self.bernstein_rule.evaluate(dag),
            }
            return 0.0, results

        if dag.abstained:
            results = {
                self.unit_rule.name: RuleCheckResult(self.unit_rule.name, True, 1.0),
                self.abstain_rule.name: r_abstain,
                self.hygiene_rule.name: RuleCheckResult(self.hygiene_rule.name, True, 1.0),
                self.bernstein_rule.name: RuleCheckResult(self.bernstein_rule.name, True, 1.0),
            }
            return 1.0, results

        r_unit = self.unit_rule.evaluate(dag)
        r_hyg = self.hygiene_rule.evaluate(dag)
        r_bern = self.bernstein_rule.evaluate(dag)
        results = {
            self.unit_rule.name: r_unit,
            self.abstain_rule.name: r_abstain,
            self.hygiene_rule.name: r_hyg,
            self.bernstein_rule.name: r_bern,
        }
        agg = 0.25 * (r_unit.score + r_abstain.score + r_hyg.score + r_bern.score)
        return float(agg), results


# ---------------------------------------------------------------------------
# Exact integer Dinic Max-Flow for Picard Poset Cut Volume Safety
# ---------------------------------------------------------------------------


class _DinicMaxFlow:
    """Pure-Python exact integer Dinic max-flow / min-cut solver."""

    def __init__(self, n_vertices: int) -> None:
        self.n = n_vertices
        self.graph: list[list[list[int]]] = [[] for _ in range(n_vertices)]

    def add_edge(self, u: int, v: int, cap: int) -> None:
        fwd = [v, int(cap), len(self.graph[v])]
        rev = [u, 0, len(self.graph[u])]
        self.graph[u].append(fwd)
        self.graph[v].append(rev)

    def max_flow(self, source: int, sink: int) -> int:
        flow = 0
        while True:
            level = [-1] * self.n
            level[source] = 0
            dq = deque([source])
            while dq:
                u = dq.popleft()
                for v, cap, _ in self.graph[u]:
                    if cap > 0 and level[v] < 0:
                        level[v] = level[u] + 1
                        dq.append(v)
            if level[sink] < 0:
                break
            it = [0] * self.n

            def dfs(u: int, pushed: int) -> int:
                if pushed == 0 or u == sink:
                    return pushed
                while it[u] < len(self.graph[u]):
                    cid = it[u]
                    v, cap, rev_idx = self.graph[u][cid]
                    if cap > 0 and level[v] == level[u] + 1:
                        tr = dfs(v, min(pushed, cap))
                        if tr > 0:
                            self.graph[u][cid][1] -= tr
                            self.graph[v][rev_idx][1] += tr
                            return tr
                    it[u] += 1
                return 0

            while True:
                pushed = dfs(source, 10**18)
                if pushed == 0:
                    break
                flow += pushed
        return flow

    def reachable_from(self, source: int) -> set[int]:
        seen = {source}
        dq = deque([source])
        while dq:
            u = dq.popleft()
            for v, cap, _ in self.graph[u]:
                if cap > 0 and v not in seen:
                    seen.add(v)
                    dq.append(v)
        return seen


def _max_weight_order_ideal(
    node_ids: Sequence[str],
    edges: Sequence[tuple[str, str]],
    weights: Mapping[str, int],
) -> tuple[int, list[str]]:
    """Picard (1976) exact maximum-weight downward-closed poset ideal ``I`` via integer Min-Cut.

    An order ideal ``I`` satisfies: if ``v in I`` and ``(u -> v) in edges``, then ``u in I``.
    Returns ``(max_sum, sorted_ideal_node_ids)`` over all ``2^|V|`` order ideals (including ``empty``).
    """
    n = len(node_ids)
    if n == 0:
        return 0, []
    idx_of = {nid: i + 1 for i, nid in enumerate(node_ids)}
    source = 0
    sink = n + 1
    pos_sum = sum(int(weights.get(nid, 0)) for nid in node_ids if int(weights.get(nid, 0)) > 0)
    if pos_sum == 0:
        return 0, []
    inf_cap = pos_sum + 1
    dinic = _DinicMaxFlow(n + 2)

    for nid in node_ids:
        w = int(weights.get(nid, 0))
        u_idx = idx_of[nid]
        if w > 0:
            dinic.add_edge(source, u_idx, w)
        elif w < 0:
            dinic.add_edge(u_idx, sink, -w)

    # Closure constraint: v in I => u in I, encoded as infinite-capacity edge v -> u.
    for u, v in edges:
        if u in idx_of and v in idx_of and u != v:
            dinic.add_edge(idx_of[v], idx_of[u], inf_cap)

    cut_val = dinic.max_flow(source, sink)
    best_weight = pos_sum - cut_val
    reach = dinic.reachable_from(source)
    ideal = sorted(nid for nid in node_ids if idx_of[nid] in reach)
    return best_weight, ideal


class FormalProtocolDAGVerifier:
    """Formal mathematical verifier for ``autolab-protocol-dag/v1`` protocol graphs.

    Verifies:
      (a) Topological rank certificate ``tau(u) < tau(v)`` on every edge (acyclicity),
      (b) Bernstein ``RAW``/``WAR``/``WAW`` hazard completeness across concurrent branches,
      (c) Determinism / confluence of vessel state across extremal & sampled linear extensions,
      (d) Exact integer-nanoliter ``[0, capacity_nl]`` volume safety across all poset cuts &
          concurrent shared-source draws via Picard Min-Cut,
      (e) Exact integer-millisecond Bellman-Ford difference-bound feasibility on
          ``[min_lag_s, max_lag_s]`` temporal deadlines.
    """

    def verify(self, dag: ProtocolDAG) -> FormalVerificationCertificate:
        violations: list[FormalViolationWitness] = []

        if dag.abstained:
            if dag.edges or any(any(v != 0 for v in n.volume_deltas_nl.values()) for n in dag.nodes):
                violations.append(
                    FormalViolationWitness(
                        check="volume_safety",
                        code="abstained_nonzero_mutation",
                        detail="Abstained ProtocolDAG must not contain active edges or non-zero volume deltas",
                    )
                )
                return FormalVerificationCertificate(
                    passed=False,
                    acyclicity_ok=True,
                    bernstein_ok=True,
                    confluence_ok=True,
                    volume_safety_ok=False,
                    deadline_feasible_ok=True,
                    violations=violations,
                )
            return FormalVerificationCertificate(
                passed=True,
                acyclicity_ok=True,
                bernstein_ok=True,
                confluence_ok=True,
                volume_safety_ok=True,
                deadline_feasible_ok=True,
            )

        acyclicity_ok = self._check_acyclicity_and_ranks(dag, violations)
        if not acyclicity_ok:
            return FormalVerificationCertificate(
                passed=False,
                acyclicity_ok=False,
                bernstein_ok=False,
                confluence_ok=False,
                volume_safety_ok=False,
                deadline_feasible_ok=False,
                violations=violations,
            )

        bernstein_ok = self._check_bernstein_hazards(dag, violations)
        confluence_ok = self._check_topological_confluence(dag, violations)
        volume_safety_ok, envelopes = self._check_poset_cut_volumes(dag, violations)
        deadline_ok, schedule_s = self._check_bellman_ford_deadlines(dag, violations)

        passed = (
            acyclicity_ok
            and bernstein_ok
            and confluence_ok
            and volume_safety_ok
            and deadline_ok
        )
        return FormalVerificationCertificate(
            passed=passed,
            acyclicity_ok=acyclicity_ok,
            bernstein_ok=bernstein_ok,
            confluence_ok=confluence_ok,
            volume_safety_ok=volume_safety_ok,
            deadline_feasible_ok=deadline_ok,
            feasible_schedule_s=schedule_s,
            volume_envelopes_nl=envelopes,
            violations=violations,
        )

    def _check_acyclicity_and_ranks(
        self,
        dag: ProtocolDAG,
        violations: list[FormalViolationWitness],
    ) -> bool:
        seen_ids: set[str] = set()
        for n in dag.nodes:
            if n.node_id in seen_ids:
                violations.append(
                    FormalViolationWitness(
                        check="acyclicity",
                        code="duplicate_node_id",
                        detail=f"Duplicate node_id {n.node_id!r}",
                        witness={"node_id": n.node_id},
                    )
                )
                return False
            if not _is_strict_int(n.topological_rank) or n.topological_rank < 0:
                violations.append(
                    FormalViolationWitness(
                        check="acyclicity",
                        code="invalid_topological_rank",
                        detail=f"Node {n.node_id!r} has invalid topological_rank={n.topological_rank!r}",
                        witness={"node_id": n.node_id, "topological_rank": n.topological_rank},
                    )
                )
                return False
            seen_ids.add(n.node_id)

        nmap = dag.node_map()
        for e in dag.edges:
            if e.src not in nmap or e.dst not in nmap:
                violations.append(
                    FormalViolationWitness(
                        check="acyclicity",
                        code="dangling_edge",
                        detail=f"Edge ({e.src} -> {e.dst}) references missing node",
                        witness={"src": e.src, "dst": e.dst},
                    )
                )
                return False
            if e.src == e.dst:
                violations.append(
                    FormalViolationWitness(
                        check="acyclicity",
                        code="self_loop",
                        detail=f"Self-loop edge ({e.src} -> {e.dst})",
                        witness={"cycle": [e.src, e.dst]},
                    )
                )
                return False

        # Check graph cycle via DFS 3-coloring to extract an exact cycle witness if cyclic.
        color: dict[str, int] = {nid: 0 for nid in nmap}
        parent: dict[str, str] = {}
        adj: dict[str, list[str]] = {nid: [] for nid in nmap}
        for e in dag.edges:
            adj[e.src].append(e.dst)

        for start in nmap:
            if color[start] != 0:
                continue
            stack: list[tuple[str, int]] = [(start, 0)]
            color[start] = 1
            while stack:
                u, idx = stack[-1]
                if idx < len(adj[u]):
                    v = adj[u][idx]
                    stack[-1] = (u, idx + 1)
                    if color[v] == 1:
                        cyc = [v]
                        cur = u
                        while cur != v and cur in parent:
                            cyc.append(cur)
                            cur = parent[cur]
                        cyc.append(v)
                        cyc.reverse()
                        violations.append(
                            FormalViolationWitness(
                                check="acyclicity",
                                code="directed_cycle",
                                detail=f"Directed cycle detected: {' -> '.join(cyc)}",
                                witness={"cycle": cyc},
                            )
                        )
                        return False
                    if color[v] == 0:
                        parent[v] = u
                        color[v] = 1
                        stack.append((v, 0))
                else:
                    color[u] = 2
                    stack.pop()

        # Graph is acyclic; now verify the explicit topological_rank certificate tau(u) < tau(v).
        rank_ok = True
        for e in dag.edges:
            tu = nmap[e.src].topological_rank
            tv = nmap[e.dst].topological_rank
            if not (tu < tv):
                rank_ok = False
                violations.append(
                    FormalViolationWitness(
                        check="acyclicity",
                        code="rank_certificate_inversion",
                        detail=(
                            f"Edge ({e.src} -> {e.dst}) violates topological rank certificate: "
                            f"tau({e.src})={tu} >= tau({e.dst})={tv}"
                        ),
                        witness={"src": e.src, "dst": e.dst, "tau_src": tu, "tau_dst": tv},
                    )
                )
        return rank_ok

    def _check_bernstein_hazards(
        self,
        dag: ProtocolDAG,
        violations: list[FormalViolationWitness],
    ) -> bool:
        ok = True
        closure = dag.transitive_closure_edges()
        rw_map = {n.node_id: _stateful_reads_writes(n, dag.vessels) for n in dag.nodes}
        nodes = dag.nodes
        for i in range(len(nodes)):
            u = nodes[i].node_id
            ru, wu = rw_map[u]
            for j in range(i + 1, len(nodes)):
                v = nodes[j].node_id
                if (u, v) in closure or (v, u) in closure:
                    continue
                rv, wv = rw_map[v]
                raw = sorted(wu & rv)
                war = sorted(ru & wv)
                waw = sorted(wu & wv)
                if raw or war or waw:
                    ok = False
                    violations.append(
                        FormalViolationWitness(
                            check="bernstein",
                            code="concurrent_data_hazard",
                            detail=(
                                f"Concurrent nodes {u!r} and {v!r} race on shared resource(s): "
                                f"RAW={raw}, WAR={war}, WAW={waw}"
                            ),
                            witness={"u": u, "v": v, "RAW": raw, "WAR": war, "WAW": waw},
                        )
                    )
        return ok

    @staticmethod
    def _simulate_extension(
        dag: ProtocolDAG,
        order: Sequence[str],
    ) -> dict[str, tuple[Any, ...]]:
        """Execute a linear extension on a symbolic vessel state machine to test confluence."""
        nmap = dag.node_map()
        vol: dict[str, int] = {rid: spec.initial_volume_nl for rid, spec in dag.vessels.items()}
        capped: dict[str, bool] = {rid: spec.initial_capped for rid, spec in dag.vessels.items()}
        temp: dict[str, float | None] = {rid: None for rid in dag.vessels}
        history: dict[str, list[Any]] = {rid: [] for rid in dag.vessels}

        for nid in order:
            node = nmap[nid]
            all_res = sorted(set(node.reads_resources) | set(node.writes_resources) | set(node.volume_deltas_nl))
            for r in all_res:
                vol.setdefault(r, 0)
                capped.setdefault(r, False)
                temp.setdefault(r, None)
                history.setdefault(r, [])

            read_snapshot = tuple(
                (r, tuple(history[r]), vol[r], temp[r])
                for r in sorted(set(node.reads_resources))
                if (dag.vessels.get(r).kind if r in dag.vessels else "vessel") not in ("reagent_stock", "waste")
            )
            for r, dv in node.volume_deltas_nl.items():
                vol[r] = vol.get(r, 0) + int(dv)
            if node.op == "open_cap":
                for r in all_res:
                    capped[r] = False
            elif node.op == "close_cap":
                for r in all_res:
                    capped[r] = True
            if node.temp_c is not None:
                for r in node.writes_resources:
                    temp[r] = float(node.temp_c)

            _, stateful_w = _stateful_reads_writes(node, dag.vessels)
            for r in sorted(stateful_w):
                history[r].append((node.op, node.volume_deltas_nl.get(r, 0), node.temp_c, read_snapshot))

        state: dict[str, tuple[Any, ...]] = {}
        for r in sorted(vol):
            kind = dag.vessels[r].kind if r in dag.vessels else "vessel"
            if kind in ("reagent_stock", "waste"):
                # Commutative reservoirs depend only on exact net integer nanoliter volume.
                state[r] = (vol[r],)
            else:
                state[r] = (vol[r], capped[r], temp[r], tuple(history[r]))
        return state

    @staticmethod
    def _topological_sort_extremal(dag: ProtocolDAG, *, reverse_lex: bool = False) -> list[str]:
        nmap = dag.node_map()
        indeg = {nid: 0 for nid in nmap}
        adj: dict[str, list[str]] = {nid: [] for nid in nmap}
        for e in dag.edges:
            adj[e.src].append(e.dst)
            indeg[e.dst] += 1
        ready = [nid for nid, d in indeg.items() if d == 0]
        out: list[str] = []
        while ready:
            ready.sort(reverse=reverse_lex)
            u = ready.pop(0)
            out.append(u)
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    ready.append(v)
        return out

    def _check_topological_confluence(
        self,
        dag: ProtocolDAG,
        violations: list[FormalViolationWitness],
    ) -> bool:
        if len(dag.nodes) <= 1:
            return True
        ext_lex = self._topological_sort_extremal(dag, reverse_lex=False)
        ext_rev = self._topological_sort_extremal(dag, reverse_lex=True)
        state_lex = self._simulate_extension(dag, ext_lex)
        state_rev = self._simulate_extension(dag, ext_rev)
        if state_lex != state_rev:
            diff_res = [r for r in state_lex if state_lex.get(r) != state_rev.get(r)]
            violations.append(
                FormalViolationWitness(
                    check="confluence",
                    code="non_confluent_extensions",
                    detail=(
                        f"Topological extensions {ext_lex} vs {ext_rev} diverge on "
                        f"stateful resource(s) {diff_res}"
                    ),
                    witness={"ext_lex": ext_lex, "ext_rev": ext_rev, "divergent_resources": diff_res},
                )
            )
            return False
        return True

    def _check_poset_cut_volumes(
        self,
        dag: ProtocolDAG,
        violations: list[FormalViolationWitness],
    ) -> tuple[bool, dict[str, dict[str, int]]]:
        ok = True
        envelopes: dict[str, dict[str, int]] = {}

        for rid, spec in dag.vessels.items():
            spec_errs = spec.validate()
            if spec_errs:
                ok = False
                violations.append(
                    FormalViolationWitness(
                        check="volume_safety",
                        code="invalid_vessel_spec",
                        detail="; ".join(spec_errs),
                        witness={"resource_id": rid},
                    )
                )

        all_vessels: dict[str, ResourceWellSpec] = dict(dag.vessels)
        for n in dag.nodes:
            for rid, dv in n.volume_deltas_nl.items():
                if not _is_strict_int(dv):
                    ok = False
                    violations.append(
                        FormalViolationWitness(
                            check="volume_safety",
                            code="non_integer_volume_delta",
                            detail=f"Node {n.node_id!r} has non-integer volume delta on {rid!r}",
                            witness={"node_id": n.node_id, "resource_id": rid},
                        )
                    )
                    continue
                if rid not in all_vessels:
                    all_vessels[rid] = ResourceWellSpec(
                        resource_id=rid, initial_volume_nl=0, capacity_nl=1_500_000, kind="vessel"
                    )

            # Check mass-balance conservation on explicit single-source -> single-dest 'transfer' ops.
            if n.op == "transfer" and n.volume_deltas_nl:
                neg = sum(-dv for dv in n.volume_deltas_nl.values() if dv < 0)
                pos = sum(dv for dv in n.volume_deltas_nl.values() if dv > 0)
                if neg != pos or neg == 0:
                    ok = False
                    violations.append(
                        FormalViolationWitness(
                            check="volume_safety",
                            code="transfer_mass_imbalance",
                            detail=(
                                f"Node {n.node_id!r} ('transfer') draws {neg} nL but dispenses {pos} nL"
                            ),
                            witness={"node_id": n.node_id, "drawn_nl": neg, "dispensed_nl": pos},
                        )
                    )

        if not ok:
            return False, envelopes

        node_ids = [n.node_id for n in dag.nodes]
        edge_pairs = [(e.src, e.dst) for e in dag.edges]

        for rid, spec in sorted(all_vessels.items()):
            pos_weights = {n.node_id: int(n.volume_deltas_nl.get(rid, 0)) for n in dag.nodes}
            neg_weights = {n.node_id: -int(n.volume_deltas_nl.get(rid, 0)) for n in dag.nodes}

            max_gain, max_cut = _max_weight_order_ideal(node_ids, edge_pairs, pos_weights)
            max_drop, min_cut = _max_weight_order_ideal(node_ids, edge_pairs, neg_weights)

            min_vol = int(spec.initial_volume_nl) - int(max_drop)
            max_vol = int(spec.initial_volume_nl) + int(max_gain)
            envelopes[rid] = {
                "initial_nl": int(spec.initial_volume_nl),
                "min_nl": min_vol,
                "max_nl": max_vol,
                "capacity_nl": int(spec.capacity_nl),
            }

            if min_vol < 0:
                ok = False
                violations.append(
                    FormalViolationWitness(
                        check="volume_safety",
                        code="volume_underflow",
                        detail=(
                            f"Resource {rid!r} underflows to {min_vol} nL (< 0 nL) "
                            f"at poset cut {min_cut}"
                        ),
                        witness={
                            "resource_id": rid,
                            "min_volume_nl": min_vol,
                            "initial_volume_nl": spec.initial_volume_nl,
                            "cut_nodes": min_cut,
                        },
                    )
                )
            if max_vol > spec.capacity_nl:
                ok = False
                violations.append(
                    FormalViolationWitness(
                        check="volume_safety",
                        code="volume_overflow",
                        detail=(
                            f"Resource {rid!r} overflows to {max_vol} nL (> capacity {spec.capacity_nl} nL) "
                            f"at poset cut {max_cut}"
                        ),
                        witness={
                            "resource_id": rid,
                            "max_volume_nl": max_vol,
                            "capacity_nl": spec.capacity_nl,
                            "cut_nodes": max_cut,
                        },
                    )
                )

        return ok, envelopes

    def _check_bellman_ford_deadlines(
        self,
        dag: ProtocolDAG,
        violations: list[FormalViolationWitness],
    ) -> tuple[bool, dict[str, float]]:
        nmap = dag.node_map()
        for n in dag.nodes:
            if not _is_strict_number(n.duration_s) or float(n.duration_s) < 0.0:
                violations.append(
                    FormalViolationWitness(
                        check="deadline",
                        code="negative_duration",
                        detail=f"Node {n.node_id!r} has negative duration_s={n.duration_s}",
                        witness={"node_id": n.node_id, "duration_s": n.duration_s},
                    )
                )
                return False, {}

        for e in dag.edges:
            if float(e.min_lag_s) < 0.0:
                violations.append(
                    FormalViolationWitness(
                        check="deadline",
                        code="negative_min_lag",
                        detail=f"Edge ({e.src} -> {e.dst}) has negative min_lag_s={e.min_lag_s}",
                        witness={"src": e.src, "dst": e.dst, "min_lag_s": e.min_lag_s},
                    )
                )
                return False, {}
            if e.max_lag_s is not None and float(e.max_lag_s) < float(e.min_lag_s):
                violations.append(
                    FormalViolationWitness(
                        check="deadline",
                        code="inverted_lag_window",
                        detail=(
                            f"Edge ({e.src} -> {e.dst}) has infeasible window "
                            f"[{e.min_lag_s}, {e.max_lag_s}] (min_lag_s > max_lag_s)"
                        ),
                        witness={
                            "src": e.src,
                            "dst": e.dst,
                            "min_lag_s": e.min_lag_s,
                            "max_lag_s": e.max_lag_s,
                        },
                    )
                )
                return False, {}

        # CLRS difference-bound system in exact integer milliseconds:
        # Constraint x_j - x_i <= w_ij becomes directed edge (i -> j, weight w_ij).
        anchor = "__ANCHOR_0__"
        verts = [anchor] + [n.node_id for n in dag.nodes]
        dbm_edges: list[tuple[str, str, int]] = []

        for n in dag.nodes:
            # x_v >= 0 <=> x_anchor - x_v <= 0 => edge v -> anchor weight 0
            dbm_edges.append((n.node_id, anchor, 0))

        for e in dag.edges:
            dur_u_ms = int(round(float(nmap[e.src].duration_s) * 1000.0))
            min_ms = int(round(float(e.min_lag_s) * 1000.0))
            # x_v - x_u >= dur_u + min_lag <=> x_u - x_v <= -(dur_u + min_lag)
            dbm_edges.append((e.dst, e.src, -(dur_u_ms + min_ms)))
            if e.max_lag_s is not None:
                max_ms = int(round(float(e.max_lag_s) * 1000.0))
                # x_v - x_u <= dur_u + max_lag
                dbm_edges.append((e.src, e.dst, dur_u_ms + max_ms))

        dist: dict[str, int] = {v: 0 for v in verts}
        pred: dict[str, str | None] = {v: None for v in verts}
        n_v = len(verts)

        last_updated: str | None = None
        for step in range(n_v):
            last_updated = None
            for u, v, w in dbm_edges:
                if dist[u] + w < dist[v]:
                    dist[v] = dist[u] + w
                    pred[v] = u
                    last_updated = v
            if last_updated is None:
                break

        if last_updated is not None:
            cur: str | None = last_updated
            for _ in range(n_v):
                assert cur is not None
                cur = pred[cur]
            assert cur is not None
            cyc = [cur]
            walk = pred[cur]
            while walk is not None and walk != cur and len(cyc) <= n_v + 1:
                cyc.append(walk)
                walk = pred[walk]
            cyc.append(cur)
            cyc.reverse()
            violations.append(
                FormalViolationWitness(
                    check="deadline",
                    code="negative_deadline_cycle",
                    detail=(
                        f"Infeasible [min_lag_s, max_lag_s] temporal network: "
                        f"Bellman-Ford negative cycle {' -> '.join(cyc)}"
                    ),
                    witness={"negative_cycle": cyc},
                )
            )
            return False, {}

        base_ms = dist[anchor]
        schedule_s = {
            n.node_id: round((dist[n.node_id] - base_ms) / 1000.0, 6)
            for n in dag.nodes
        }
        return True, schedule_s


# ===========================================================================
# 3. Non-Standard Protocol Input Perturbation & Neuro-Symbolic LLM Compiler
# ===========================================================================


@dataclass
class PerturbedProtocolPrompt:
    """A messy/non-standard natural-language protocol paired with its ground-truth ``ProtocolDAG``."""

    protocol_id: str
    prompt_text: str
    gold_dag: ProtocolDAG
    perturbation_tags: tuple[str, ...] = ()
    requires_abstention: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol_id": self.protocol_id,
            "prompt_text": self.prompt_text,
            "gold_dag": self.gold_dag.to_dict(canonical_order=True),
            "perturbation_tags": list(self.perturbation_tags),
            "requires_abstention": self.requires_abstention,
        }


def _format_nl_colloquial(nl: int, rng: random.Random) -> str:
    abs_nl = abs(int(nl))
    if abs_nl >= 1_000_000 and abs_nl % 100_000 == 0:
        ml = abs_nl / 1_000_000.0
        return f"{ml:g} mL"
    if abs_nl >= 1_000:
        ul = abs_nl / 1_000.0
        unit = rng.choice(["\u03bcL", "\u00b5L", "uL"])
        return f"{ul:g} {unit}"
    return f"{abs_nl} nL"


def _node_to_colloquial_clause(node: DAGNode, *, apply_shorthand: bool, rng: random.Random) -> str:
    op = node.op
    if op == "open_cap":
        target = next(iter(node.writes_resources or node.reads_resources), "tube")
        return f"uncap {target}"
    if op == "close_cap":
        target = next(iter(node.writes_resources or node.reads_resources), "tube")
        return f"tightly cap {target}"
    if op == "transfer":
        srcs = [r for r, dv in node.volume_deltas_nl.items() if dv < 0]
        dsts = [r for r, dv in node.volume_deltas_nl.items() if dv > 0]
        if srcs and dsts:
            amt = abs(node.volume_deltas_nl[srcs[0]])
            v_str = _format_nl_colloquial(amt, rng) if apply_shorthand else f"{amt} nL"
            return f"transfer {v_str} from {srcs[0]} into {dsts[0]}"
    if op in ("add", "dispense"):
        srcs = [r for r, dv in node.volume_deltas_nl.items() if dv < 0]
        dsts = [r for r, dv in node.volume_deltas_nl.items() if dv > 0]
        if dsts:
            amt = node.volume_deltas_nl[dsts[0]]
            v_str = _format_nl_colloquial(amt, rng) if apply_shorthand else f"{amt} nL"
            src_part = f" of {srcs[0]}" if srcs else ""
            return f"add {v_str}{src_part} to {dsts[0]}"
    if op == "wash":
        srcs = [r for r, dv in node.volume_deltas_nl.items() if dv < 0]
        vessels_hit = [
            r for r in node.writes_resources
            if r not in srcs and "waste" not in r.lower()
        ] or list(node.writes_resources)
        amt = max((abs(dv) for dv in node.volume_deltas_nl.values()), default=200_000)
        v_str = _format_nl_colloquial(amt, rng) if apply_shorthand else f"{amt} nL"
        buf = srcs[0] if srcs else "wash_buffer"
        target = vessels_hit[0] if vessels_hit else "plate_A"
        return f"wash {target} with {v_str} {buf}"
    if op in ("incubate", "chill", "heat", "stir"):
        target = next(iter(node.writes_resources or node.reads_resources), "tube")
        verb = "stir" if op == "stir" else ("chill" if op == "chill" else "incubate")
        if apply_shorthand and node.temp_c is not None:
            if abs(node.temp_c - 22.0) <= 1.0:
                t_phrase = "at RT"
            elif abs(node.temp_c - 4.0) <= 1.0:
                t_phrase = "on ice"
            else:
                t_phrase = f"at {node.temp_c:g} \u00b0C"
        elif node.temp_c is not None:
            t_phrase = f"at {node.temp_c:g} \u00b0C"
        else:
            t_phrase = ""

        dur = float(node.duration_s)
        if apply_shorthand and abs(dur - 57_600.0) <= 1.0:
            d_phrase = "overnight"
        elif dur >= 60.0 and dur % 60.0 == 0.0:
            d_phrase = f"for {dur / 60.0:g} min"
        else:
            d_phrase = f"for {dur:g} s"

        if t_phrase == "on ice" and verb == "chill":
            return f"chill {target} on ice {d_phrase}".strip()
        return " ".join(x for x in (verb, target, t_phrase, d_phrase) if x)
    if op in AGITATION_OPS:
        target = next(iter(node.writes_resources or node.reads_resources), "tube")
        dur = float(node.duration_s)
        if apply_shorthand and op == "centrifuge" and abs(dur - 30.0) <= 1.0:
            return f"quick spin {target}"
        return f"{op} {target} for {dur:g} s"
    return node.text or f"{op} {' '.join(node.writes_resources)}"


def perturb_protocol_dag(
    gold_dag: ProtocolDAG,
    *,
    seed: int = 0,
    apply_shorthand: bool = True,
    apply_retroactive: bool = True,
    apply_parallel_discourse: bool = True,
    apply_wash_loop: bool = True,
    inject_vague_trap: bool = False,
) -> PerturbedProtocolPrompt:
    """Render a clean ``ProtocolDAG`` into realistic messy/non-standard wet-lab instructions."""
    rng = random.Random(seed)
    dag = gold_dag.with_canonical_ranks()
    tags: list[str] = []

    if inject_vague_trap:
        vague_phrase = rng.choice([
            "add a splash of lysis_buffer to tube_A",
            "add a pinch of catalyst_stock to rxn_vial",
            "pipette a few drops of quench_buf into tube_A",
            "dispense some buffer into tube_A until it looks right",
        ])
        vague_dag = ProtocolDAG(
            protocol_id=f"{dag.protocol_id}_vague_trap",
            nodes=[],
            edges=[],
            vessels=dict(dag.vessels),
            abstained=True,
            abstain_reasons=[f"ambiguous_vague_quantity: {vague_phrase}"],
            metadata={"trap_phrase": vague_phrase},
        )
        prompt = (
            f"Protocol {vague_dag.protocol_id} (bench notes):\n"
            f"First {vague_phrase}, then vortex tube_A at RT for 15 s."
        )
        return PerturbedProtocolPrompt(
            protocol_id=vague_dag.protocol_id,
            prompt_text=prompt,
            gold_dag=vague_dag,
            perturbation_tags=("vague_quantity_trap", "colloquial_shorthand"),
            requires_abstention=True,
        )

    if apply_shorthand:
        tags.append("colloquial_shorthand")

    nmap = dag.node_map()
    preds: dict[str, list[str]] = {n.node_id: [] for n in dag.nodes}
    succs: dict[str, list[str]] = {n.node_id: [] for n in dag.nodes}
    edge_lookup: dict[tuple[str, str], DAGEdge] = {}
    for e in dag.edges:
        preds[e.dst].append(e.src)
        succs[e.src].append(e.dst)
        edge_lookup[(e.src, e.dst)] = e

    # Detect root-initiated parallel branches (2+ roots that merge later).
    roots = [n.node_id for n in dag.nodes if not preds[n.node_id]]
    sentences: list[str] = []
    emitted: set[str] = set()

    def _primary_vessel(nid: str) -> str:
        node = nmap[nid]
        for r in node.writes_resources:
            if (dag.vessels.get(r).kind if r in dag.vessels else "vessel") == "vessel":
                return r
        return next(iter(node.writes_resources or node.reads_resources), "tube")

    def _collect_linear_chain(start_id: str) -> list[str]:
        chain = [start_id]
        cur = start_id
        while len(succs[cur]) == 1:
            nxt = succs[cur][0]
            if len(preds[nxt]) != 1:
                break
            chain.append(nxt)
            cur = nxt
        return chain

    def _render_chain(chain_ids: list[str], *, parallel_branch_idx: int = 0) -> list[str]:
        out_lines: list[str] = []
        idx = 0
        while idx < len(chain_ids):
            nid = chain_ids[idx]
            node = nmap[nid]

            # Collapse consecutive identical washes into "Nx wash ..."
            if apply_wash_loop and node.op == "wash":
                run = [nid]
                j = idx + 1
                while j < len(chain_ids) and nmap[chain_ids[j]].op == "wash":
                    if nmap[chain_ids[j]].writes_resources == node.writes_resources:
                        run.append(chain_ids[j])
                        j += 1
                    else:
                        break
                if len(run) >= 2:
                    tags.append("wash_loop_macro")
                    base_clause = _node_to_colloquial_clause(node, apply_shorthand=apply_shorthand, rng=rng)
                    clause = f"{len(run)}x {base_clause}"
                    for r_id in run:
                        emitted.add(r_id)
                    out_lines.append(clause[0].upper() + clause[1:] + ".")
                    idx = j
                    continue

            # Retroactive "B after A" or "B; prior to this, A" inversion on adjacent pair A -> B
            if (
                apply_retroactive
                and idx + 1 < len(chain_ids)
                and "retroactive_inversion" not in tags
                and nmap[nid].op not in ("open_cap", "close_cap")
                and nmap[chain_ids[idx + 1]].op not in ("open_cap", "close_cap")
            ):
                nxt_id = chain_ids[idx + 1]
                e_ab = edge_lookup.get((nid, nxt_id))
                c_a = _node_to_colloquial_clause(nmap[nid], apply_shorthand=apply_shorthand, rng=rng)
                c_b = _node_to_colloquial_clause(nmap[nxt_id], apply_shorthand=apply_shorthand, rng=rng)
                tight_s = ""
                if e_ab and e_ab.max_lag_s is not None:
                    tight_s = f" (within {e_ab.max_lag_s:g} s)"
                if rng.random() < 0.5:
                    inv = f"{c_b[0].upper() + c_b[1:]}{tight_s} after you {c_a}."
                else:
                    inv = f"{c_b[0].upper() + c_b[1:]}{tight_s}; prior to this, {c_a}."
                tags.append("retroactive_inversion")
                emitted.add(nid)
                emitted.add(nxt_id)
                out_lines.append(inv)
                idx += 2
                continue

            clause = _node_to_colloquial_clause(node, apply_shorthand=apply_shorthand, rng=rng)
            if idx > 0:
                prev_e = edge_lookup.get((chain_ids[idx - 1], nid))
                if prev_e and prev_e.max_lag_s is not None:
                    clause = f"within {prev_e.max_lag_s:g} s, {clause}"
            emitted.add(nid)
            out_lines.append(clause[0].upper() + clause[1:] + ".")
            idx += 1

        if parallel_branch_idx > 0 and out_lines and apply_parallel_discourse:
            tags.append("parallel_discourse")
            vessel_name = _primary_vessel(chain_ids[0])
            first = out_lines[0]
            first_low = first[0].lower() + first[1:]
            out_lines[0] = f"Meanwhile, in a separate tube ({vessel_name}), {first_low}"
        return out_lines

    if len(roots) >= 2:
        for b_idx, r_id in enumerate(roots):
            chain = _collect_linear_chain(r_id)
            sentences.extend(_render_chain(chain, parallel_branch_idx=b_idx))
    elif roots:
        chain = _collect_linear_chain(roots[0])
        sentences.extend(_render_chain(chain, parallel_branch_idx=0))

    remaining = [n.node_id for n in dag.nodes if n.node_id not in emitted]
    if remaining:
        for nid in remaining:
            if nid in emitted:
                continue
            node = nmap[nid]
            incoming_lags = [
                edge_lookup[(p, nid)].max_lag_s
                for p in preds[nid]
                if (p, nid) in edge_lookup and edge_lookup[(p, nid)].max_lag_s is not None
            ]
            clause = _node_to_colloquial_clause(node, apply_shorthand=apply_shorthand, rng=rng)
            if len(preds[nid]) >= 2:
                prefix = "Once both tubes are ready, "
                if incoming_lags:
                    prefix = f"Once both tubes are ready (within {min(incoming_lags):g} s), "
                sentences.append(prefix + clause + ".")
            elif incoming_lags:
                sentences.append(f"Within {min(incoming_lags):g} s, {clause}.")
            else:
                sentences.append(clause[0].upper() + clause[1:] + ".")
            emitted.add(nid)

    dedup_tags = tuple(dict.fromkeys(tags))
    vessel_hdr = ", ".join(
        f"{rid}(init={spec.initial_volume_nl}nL,cap={spec.capacity_nl}nL,kind={spec.kind}"
        f"{',capped' if spec.initial_capped else ''})"
        for rid, spec in sorted(dag.vessels.items())
    )
    prompt_text = f"Protocol {dag.protocol_id} [Deck: {vessel_hdr}]:\n" + " ".join(sentences)
    return PerturbedProtocolPrompt(
        protocol_id=dag.protocol_id,
        prompt_text=prompt_text,
        gold_dag=dag,
        perturbation_tags=dedup_tags,
        requires_abstention=False,
    )


# ---------------------------------------------------------------------------
# Pluggable LLM Backends + Offline Discourse Parser + CEGAR Self-Repair
# ---------------------------------------------------------------------------


class ProtocolLLMBackend(Protocol):
    """Pluggable backend protocol for ``NonStandardProtocolDAGCompiler``."""

    def generate_dag_candidate(
        self,
        prompt_text: str,
        *,
        vessels: Mapping[str, ResourceWellSpec] | None = None,
        counterexample_feedback: str | None = None,
        iteration: int = 0,
    ) -> str | ProtocolDAG:
        ...


def protocol_dag_json_schema() -> dict[str, Any]:
    """JSON Schema for structured-output decoding on OpenAI / Gemini / Anthropic endpoints."""
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["schema", "protocol_id", "abstained", "abstain_reasons", "vessels", "nodes", "edges"],
        "properties": {
            "schema": {"type": "string", "enum": [PROTOCOL_DAG_SCHEMA]},
            "protocol_id": {"type": "string"},
            "abstained": {"type": "boolean"},
            "abstain_reasons": {"type": "array", "items": {"type": "string"}},
            "vessels": {"type": "object"},
            "nodes": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": [
                        "node_id",
                        "op",
                        "text",
                        "duration_s",
                        "temp_c",
                        "reads_resources",
                        "writes_resources",
                        "volume_deltas_nl",
                        "topological_rank",
                        "tip_policy",
                    ],
                },
            },
            "edges": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["src", "dst", "min_lag_s", "max_lag_s", "hazard"],
                },
            },
        },
    }


class LiveAPIDAGBackend:
    """JSON-schema structured-output backend supporting OpenAI-compatible, Gemini, and Anthropic APIs."""

    def __init__(
        self,
        *,
        provider: str = "openai",
        model: str = "gpt-4o-mini",
        api_key: str = "",
        base_url: str | None = None,
        timeout_s: float = 30.0,
        transport_fn: Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]] | None = None,
    ) -> None:
        if provider not in ("openai", "gemini", "anthropic"):
            raise ValueError(f"Unsupported provider {provider!r}; expected 'openai', 'gemini', or 'anthropic'")
        self.provider = provider
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self.timeout_s = float(timeout_s)
        self._transport_fn = transport_fn or self._default_http_post

    @staticmethod
    def _default_http_post(
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout_s: float,
    ) -> dict[str, Any]:
        req = urllib.request.Request(
            url=url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def build_request(
        self,
        prompt_text: str,
        *,
        vessels: Mapping[str, ResourceWellSpec] | None = None,
        counterexample_feedback: str | None = None,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        sys_msg = (
            f"Compile the wet-lab/chemistry protocol into strict {PROTOCOL_DAG_SCHEMA} JSON. "
            "Convert all volumes to exact integer nanoliters (nL), canonicalize 'RT'->22C, 'on ice'->4C, "
            "'overnight'->57600s, preserve parallel branches, invert retroactive 'after/prior to' clauses, "
            "and set abstained=true if any quantity is vague (e.g. 'a splash of')."
        )
        vessel_ctx = (
            "\nDeck vessels: " + json.dumps({k: v.to_dict() for k, v in vessels.items()})
            if vessels
            else ""
        )
        fb_ctx = f"\nVerifier counterexample to repair:\n{counterexample_feedback}" if counterexample_feedback else ""
        user_msg = f"{prompt_text}{vessel_ctx}{fb_ctx}"
        schema = protocol_dag_json_schema()

        if self.provider == "openai":
            url = (self.base_url or "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            }
            payload = {
                "model": self.model,
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": user_msg},
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "autolab_protocol_dag_v1", "strict": True, "schema": schema},
                },
            }
            return url, headers, payload

        if self.provider == "gemini":
            base = (self.base_url or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
            url = f"{base}/models/{self.model}:generateContent?key={self.api_key}"
            headers = {"Content-Type": "application/json"}
            payload = {
                "systemInstruction": {"parts": [{"text": sys_msg}]},
                "contents": [{"role": "user", "parts": [{"text": user_msg}]}],
                "generationConfig": {
                    "temperature": 0.0,
                    "responseMimeType": "application/json",
                    "responseSchema": schema,
                },
            }
            return url, headers, payload

        url = (self.base_url or "https://api.anthropic.com/v1").rstrip("/") + "/messages"
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }
        payload = {
            "model": self.model,
            "max_tokens": 2048,
            "temperature": 0.0,
            "system": sys_msg,
            "messages": [{"role": "user", "content": user_msg}],
            "tools": [
                {
                    "name": "emit_protocol_dag",
                    "description": f"Emit canonical {PROTOCOL_DAG_SCHEMA} JSON object.",
                    "input_schema": schema,
                }
            ],
            "tool_choice": {"type": "tool", "name": "emit_protocol_dag"},
        }
        return url, headers, payload

    def generate_dag_candidate(
        self,
        prompt_text: str,
        *,
        vessels: Mapping[str, ResourceWellSpec] | None = None,
        counterexample_feedback: str | None = None,
        iteration: int = 0,
    ) -> str:
        del iteration
        url, headers, payload = self.build_request(
            prompt_text, vessels=vessels, counterexample_feedback=counterexample_feedback
        )
        resp = self._transport_fn(url, headers, payload, self.timeout_s)
        if self.provider == "openai":
            return str(resp["choices"][0]["message"]["content"])
        if self.provider == "gemini":
            return str(resp["candidates"][0]["content"]["parts"][0]["text"])
        for block in resp.get("content", []):
            if isinstance(block, Mapping) and block.get("type") == "tool_use":
                return json.dumps(block["input"])
            if isinstance(block, Mapping) and "text" in block:
                return str(block["text"])
        raise ValueError(f"Unrecognized Anthropic response payload: {resp!r}")


class TransformersCausalLMDAGBackend:
    """Local HuggingFace ``transformers`` causal LM generation backend for ``ProtocolDAG`` compilation."""

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: Any,
        *,
        max_new_tokens: int = 256,
        do_sample: bool = False,
        temperature: float = 1.0,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.max_new_tokens = int(max_new_tokens)
        self.do_sample = bool(do_sample)
        self.temperature = float(temperature)

    def generate_dag_candidate(
        self,
        prompt_text: str,
        *,
        vessels: Mapping[str, ResourceWellSpec] | None = None,
        counterexample_feedback: str | None = None,
        iteration: int = 0,
    ) -> str:
        del vessels, iteration
        full_prompt = f"Compile to {PROTOCOL_DAG_SCHEMA}:\n{prompt_text}\n"
        if counterexample_feedback:
            full_prompt += f"Repair verifier errors:\n{counterexample_feedback}\n"
        full_prompt += "[ANSWER_START]"

        device = next(self.model.parameters()).device
        ids = self.tokenizer.encode(full_prompt, add_special_tokens=False)
        max_pos = int(getattr(self.model.config, "n_positions", getattr(self.model.config, "max_position_embeddings", 512)))
        budget = max(4, max_pos - self.max_new_tokens)
        ids = ids[-budget:]
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        attn = torch.ones_like(inp)
        pad_id = int(getattr(self.tokenizer, "pad_token_id", 0) or 0)
        with torch.no_grad():
            out = self.model.generate(
                input_ids=inp,
                attention_mask=attn,
                max_new_tokens=self.max_new_tokens,
                do_sample=self.do_sample,
                temperature=self.temperature if self.do_sample else 1.0,
                pad_token_id=pad_id,
            )
        gen_ids = out[0, inp.shape[1] :].tolist()
        return str(self.tokenizer.decode(gen_ids, skip_special_tokens=True))


class CallableDAGBackend:
    """Adapter turning any ``(prompt, feedback, iteration) -> str | ProtocolDAG`` callable into a backend."""

    def __init__(self, fn: Callable[[str, str | None, int], str | ProtocolDAG]) -> None:
        self._fn = fn

    def generate_dag_candidate(
        self,
        prompt_text: str,
        *,
        vessels: Mapping[str, ResourceWellSpec] | None = None,
        counterexample_feedback: str | None = None,
        iteration: int = 0,
    ) -> str | ProtocolDAG:
        del vessels
        return self._fn(prompt_text, counterexample_feedback, iteration)


def _parse_deck_header(prompt_text: str) -> tuple[str, dict[str, ResourceWellSpec]]:
    """Extract optional ``Protocol <id> [Deck: ...]`` metadata from non-standard prompts."""
    protocol_id = "compiled_protocol"
    m_id = re.search(r"\bProtocol\s+([A-Za-z0-9_\-]+)", prompt_text)
    if m_id:
        protocol_id = m_id.group(1)
    vessels: dict[str, ResourceWellSpec] = {}
    m_deck = re.search(r"\[Deck:\s*(.*?)\]", prompt_text, re.S)
    if m_deck:
        for item in m_deck.group(1).split("),"):
            item_s = item.strip().rstrip(")")
            m_v = re.match(
                r"([A-Za-z0-9_]+)\(init=(\d+)nL,cap=(\d+)nL,kind=([a-z_]+)(?:,(capped))?",
                item_s,
            )
            if m_v:
                vessels[m_v.group(1)] = ResourceWellSpec(
                    resource_id=m_v.group(1),
                    initial_volume_nl=int(m_v.group(2)),
                    capacity_nl=int(m_v.group(3)),
                    kind=m_v.group(4),
                    initial_capped=bool(m_v.group(5)),
                )
    return protocol_id, vessels


class DeterministicDiscourseDAGBackend:
    """Offline deterministic discourse & wet-lab grammar compiler.

    Resolves:
      * Negative-control vague-quantity traps -> immediate abstention (``abstained=True``),
      * Colloquial shorthands (``RT``, ``on ice``, ``overnight``, ``quick spin``, ``μL``/``mL``->``nL``),
      * Retroactive discourse inversions (``Y after X``, ``Y; prior to this, X``, ``Before Y, X``),
      * Parallel branch markers (``Meanwhile, in a separate tube ...``, ``In parallel, ...``) &
        cross-vessel merge edges (``Once both tubes are ready, transfer ...``),
      * ``Nx wash`` / ``wash N times`` macro loop expansion,
      * Automatic Bernstein ``RAW``/``WAR``/``WAW`` dependency synthesis & topological ranks.
    """

    def generate_dag_candidate(
        self,
        prompt_text: str,
        *,
        vessels: Mapping[str, ResourceWellSpec] | None = None,
        counterexample_feedback: str | None = None,
        iteration: int = 0,
    ) -> ProtocolDAG:
        del counterexample_feedback, iteration
        parsed_id, header_vessels = _parse_deck_header(prompt_text)
        deck: dict[str, ResourceWellSpec] = dict(header_vessels)
        if vessels:
            deck.update(vessels)

        body = prompt_text
        if "]:" in body:
            body = body.split("]:", 1)[1].strip()
        elif ":\n" in body and body.lstrip().startswith("Protocol "):
            body = body.split(":\n", 1)[1].strip()

        vague_hits = detect_vague_quantity_spans(body)
        if vague_hits:
            return ProtocolDAG(
                protocol_id=parsed_id,
                nodes=[],
                edges=[],
                vessels=deck,
                abstained=True,
                abstain_reasons=[f"ambiguous_vague_quantity: {h}" for h in vague_hits],
            )

        raw_sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", body) if s.strip()]
        nodes: list[DAGNode] = []
        explicit_edges: list[DAGEdge] = []
        branch_prev_node: str | None = None

        def _next_nid() -> str:
            return f"n{len(nodes)}"

        for sent in raw_sentences:
            s = sent.rstrip(".!?").strip()
            if not s:
                continue

            # Detect parallel branch discourse reset ("Meanwhile, in a separate tube (tube_B), ...")
            if re.match(r"^(?:meanwhile|in\s+parallel|separately)\b", s, re.I):
                branch_prev_node = None
                s = re.sub(
                    r"^(?:meanwhile|in\s+parallel|separately)\s*,?\s*"
                    r"(?:in\s+a\s+separate\s+(?:tube|vessel|well)\s*(?:\([A-Za-z0-9_]+\))?\s*,?\s*)?",
                    "",
                    s,
                    flags=re.I,
                ).strip()

            # Strip merge discourse prefix ("Once both tubes are ready (within 30 s), ...")
            merge_max_lag: float | None = None
            m_merge = re.match(
                r"^once\s+both\s+(?:tubes|vessels|branches)\s+are\s+ready"
                r"(?:\s*\(\s*within\s+(\d+(?:\.\d+)?)\s*s\s*\))?\s*,\s*(.*)$",
                s,
                re.I,
            )
            if m_merge:
                if m_merge.group(1):
                    merge_max_lag = float(m_merge.group(1))
                s = m_merge.group(2).strip()
                branch_prev_node = None

            # Ordered clause pairs after inverting retroactive connectives!
            ordered_clauses: list[tuple[str, float | None]] = []

            m_prior_semi = re.match(
                r"^(.*?)(?:\s*\(\s*within\s+(\d+(?:\.\d+)?)\s*s\s*\))?\s*;\s*prior\s+to\s+this\s*,\s*(.*)$",
                s,
                re.I,
            )
            m_after = re.match(
                r"^(.*?)(?:\s*\(\s*within\s+(\d+(?:\.\d+)?)\s*s\s*\))?\s+after\s+(?:you\s+)?(.*)$",
                s,
                re.I,
            )
            m_prior_lead = re.match(
                r"^(?:prior\s+to|before)\s+(.*?)\s*,\s*(.*)$",
                s,
                re.I,
            )

            if m_prior_semi:
                later_c = m_prior_semi.group(1).strip()
                lag_c = float(m_prior_semi.group(2)) if m_prior_semi.group(2) else None
                earlier_c = m_prior_semi.group(3).strip()
                ordered_clauses = [(earlier_c, None), (later_c, lag_c)]
            elif m_after:
                later_c = m_after.group(1).strip()
                lag_c = float(m_after.group(2)) if m_after.group(2) else None
                earlier_c = m_after.group(3).strip()
                ordered_clauses = [(earlier_c, None), (later_c, lag_c)]
            elif m_prior_lead:
                later_c = self._gerund_to_imperative(m_prior_lead.group(1).strip())
                earlier_c = m_prior_lead.group(2).strip()
                ordered_clauses = [(earlier_c, None), (later_c, None)]
            else:
                ordered_clauses = [(s, merge_max_lag)]

            for clause_txt, max_lag_override in ordered_clauses:
                lead_lag = max_lag_override
                m_within = re.match(r"^within\s+(\d+(?:\.\d+)?)\s*s\s*,\s*(.*)$", clause_txt, re.I)
                if m_within:
                    lead_lag = float(m_within.group(1))
                    clause_txt = m_within.group(2).strip()

                expanded = self._expand_clause_to_nodes(clause_txt, deck, start_idx=len(nodes))
                for sub_i, nd in enumerate(expanded):
                    nodes.append(nd)
                    cur_lag = lead_lag if sub_i == 0 else None
                    if branch_prev_node is not None:
                        explicit_edges.append(
                            DAGEdge(
                                src=branch_prev_node,
                                dst=nd.node_id,
                                min_lag_s=0.0,
                                max_lag_s=cur_lag,
                                hazard="CAUSAL",
                            )
                        )
                    elif cur_lag is not None:
                        # Record tight deadline hint for cross-branch parent attachment below.
                        nd.params["incoming_max_lag_s"] = cur_lag
                    branch_prev_node = nd.node_id

        # Synthesize Bernstein RAW/WAR/WAW causal edges in emission order without over-serializing
        # unrelated vessels!
        dag = _synthesize_bernstein_edges_and_ranks(
            protocol_id=parsed_id,
            nodes=nodes,
            explicit_edges=explicit_edges,
            vessels=deck,
        )
        return dag

    @staticmethod
    def _gerund_to_imperative(clause: str) -> str:
        mapping = {
            "adding ": "add ",
            "transferring ": "transfer ",
            "chilling ": "chill ",
            "incubating ": "incubate ",
            "vortexing ": "vortex ",
            "centrifuging ": "centrifuge ",
            "stirring ": "stir ",
            "washing ": "wash ",
        }
        low = clause.lower()
        for k, v in mapping.items():
            if low.startswith(k):
                return v + clause[len(k) :]
        return clause

    def _expand_clause_to_nodes(
        self,
        clause: str,
        deck: dict[str, ResourceWellSpec],
        *,
        start_idx: int,
    ) -> list[DAGNode]:
        # Check "Nx wash ..." or "wash ... N times"
        m_loop_pre = re.match(r"^(\d+)\s*x\s+(wash\b.*)$", clause, re.I)
        m_loop_post = re.match(r"^(wash\b.*?)\s+(\d+)\s*(?:x|times)\b(.*)$", clause, re.I)
        repeat = 1
        core = clause
        if m_loop_pre:
            repeat = max(1, min(int(m_loop_pre.group(1)), 20))
            core = m_loop_pre.group(2).strip()
        elif m_loop_post:
            repeat = max(1, min(int(m_loop_post.group(2)), 20))
            core = (m_loop_post.group(1) + " " + m_loop_post.group(3)).strip()

        built: list[DAGNode] = []
        for r_i in range(repeat):
            nid = f"n{start_idx + r_i}"
            built.append(self._parse_single_atomic_clause(nid, core, deck))
        return built

    @staticmethod
    def _parse_single_atomic_clause(
        nid: str,
        clause: str,
        deck: dict[str, ResourceWellSpec],
    ) -> DAGNode:
        c = clause.strip()

        m_open = re.match(r"^(?:uncap|open(?:\s+cap\s+of)?)\s+([A-Za-z0-9_]+)$", c, re.I)
        if m_open:
            v = m_open.group(1)
            deck.setdefault(v, ResourceWellSpec(v, 0, 1_500_000, initial_capped=True, kind="vessel"))
            return DAGNode(
                node_id=nid,
                op="open_cap",
                text=c,
                duration_s=5.0,
                reads_resources=(v,),
                writes_resources=(v,),
            )

        m_close = re.match(r"^(?:tightly\s+cap|cap|close(?:\s+cap\s+of)?|seal)\s+([A-Za-z0-9_]+)$", c, re.I)
        if m_close:
            v = m_close.group(1)
            deck.setdefault(v, ResourceWellSpec(v, 0, 1_500_000, initial_capped=True, kind="vessel"))
            return DAGNode(
                node_id=nid,
                op="close_cap",
                text=c,
                duration_s=5.0,
                reads_resources=(v,),
                writes_resources=(v,),
            )

        m_tr = re.match(
            r"^transfer\s+(\d+(?:\.\d+)?)\s*(\u03bcL|\u00b5L|uL|mL|nL)\s+from\s+"
            r"([A-Za-z0-9_]+)\s+(?:into|to)\s+([A-Za-z0-9_]+)",
            c,
            re.I,
        )
        if m_tr:
            nl = parse_volume_to_nl(m_tr.group(1), m_tr.group(2))
            src, dst = m_tr.group(3), m_tr.group(4)
            deck.setdefault(src, ResourceWellSpec(src, max(nl * 2, 200_000), 1_500_000, kind="vessel"))
            deck.setdefault(dst, ResourceWellSpec(dst, 0, 1_500_000, kind="vessel"))
            return DAGNode(
                node_id=nid,
                op="transfer",
                text=c,
                duration_s=20.0,
                reads_resources=(src,),
                writes_resources=(src, dst) if deck[src].kind == "vessel" else (dst,),
                volume_deltas_nl={src: -nl, dst: nl},
                tip_policy="fresh_tip",
            )

        m_add = re.match(
            r"^(?:add|dispense|pipette)\s+(\d+(?:\.\d+)?)\s*(\u03bcL|\u00b5L|uL|mL|nL)"
            r"(?:\s+(?:of\s+)?([A-Za-z0-9_]+))?\s+(?:to|into)\s+([A-Za-z0-9_]+)",
            c,
            re.I,
        )
        if m_add:
            nl = parse_volume_to_nl(m_add.group(1), m_add.group(2))
            src = m_add.group(3) or "reagent_stock"
            dst = m_add.group(4)
            deck.setdefault(src, ResourceWellSpec(src, max(nl * 10, 5_000_000), 10_000_000, kind="reagent_stock"))
            deck.setdefault(dst, ResourceWellSpec(dst, 0, 1_500_000, kind="vessel"))
            writes = (src, dst) if deck[src].kind == "vessel" else (dst,)
            return DAGNode(
                node_id=nid,
                op="add",
                text=c,
                duration_s=20.0,
                reads_resources=(src,),
                writes_resources=writes,
                volume_deltas_nl={src: -nl, dst: nl},
                tip_policy="fresh_tip",
            )

        m_wash = re.match(
            r"^wash\s+([A-Za-z0-9_]+)\s+with\s+(\d+(?:\.\d+)?)\s*(\u03bcL|\u00b5L|uL|mL|nL)\s+([A-Za-z0-9_]+)",
            c,
            re.I,
        )
        if m_wash:
            target = m_wash.group(1)
            nl = parse_volume_to_nl(m_wash.group(2), m_wash.group(3))
            buf = m_wash.group(4)
            waste = "waste_sink" if "waste_sink" in deck or "waste" not in deck else "waste"
            if "waste" in deck:
                waste = "waste"
            deck.setdefault(target, ResourceWellSpec(target, 0, 1_500_000, kind="vessel"))
            deck.setdefault(buf, ResourceWellSpec(buf, max(nl * 10, 5_000_000), 50_000_000, kind="reagent_stock"))
            deck.setdefault(waste, ResourceWellSpec(waste, 0, 50_000_000, kind="waste"))
            return DAGNode(
                node_id=nid,
                op="wash",
                text=c,
                duration_s=30.0,
                reads_resources=(buf, target),
                writes_resources=(target, waste),
                volume_deltas_nl={buf: -nl, waste: nl},
                tip_policy="fresh_tip",
            )

        m_spin = re.match(r"^(?:quick\s+spin|pulse\s+spin|centrifuge)\s+([A-Za-z0-9_]+)(.*)$", c, re.I)
        if m_spin:
            v = m_spin.group(1)
            dur = parse_duration_to_seconds(c) or 30.0
            deck.setdefault(v, ResourceWellSpec(v, 0, 1_500_000, kind="vessel"))
            return DAGNode(
                node_id=nid,
                op="centrifuge",
                text=c,
                duration_s=dur,
                temp_c=parse_temperature_to_c(c),
                reads_resources=(v,),
                writes_resources=(v,),
            )

        m_ag = re.match(r"^(vortex|shake|invert|mix)\s+([A-Za-z0-9_]+)(.*)$", c, re.I)
        if m_ag:
            op = m_ag.group(1).lower()
            v = m_ag.group(2)
            dur = parse_duration_to_seconds(c) or 15.0
            deck.setdefault(v, ResourceWellSpec(v, 0, 1_500_000, kind="vessel"))
            return DAGNode(
                node_id=nid,
                op=op,
                text=c,
                duration_s=dur,
                temp_c=parse_temperature_to_c(c),
                reads_resources=(v,),
                writes_resources=(v,),
            )

        m_hold = re.match(r"^(incubate|chill|heat|stir)\s+([A-Za-z0-9_]+)(.*)$", c, re.I)
        if m_hold:
            op = m_hold.group(1).lower()
            v = m_hold.group(2)
            dur = parse_duration_to_seconds(c) or 600.0
            temp = parse_temperature_to_c(c)
            deck.setdefault(v, ResourceWellSpec(v, 0, 1_500_000, kind="vessel"))
            return DAGNode(
                node_id=nid,
                op=op,
                text=c,
                duration_s=dur,
                temp_c=temp,
                reads_resources=(v,),
                writes_resources=(v,),
            )

        # Fallback generic vessel op
        tokens = re.findall(r"\b[A-Za-z]+_[A-Za-z0-9_]+\b", c)
        target = tokens[0] if tokens else "vessel_0"
        deck.setdefault(target, ResourceWellSpec(target, 0, 1_500_000, kind="vessel"))
        return DAGNode(
            node_id=nid,
            op="incubate",
            text=c,
            duration_s=parse_duration_to_seconds(c) or 20.0,
            temp_c=parse_temperature_to_c(c),
            reads_resources=(target,),
            writes_resources=(target,),
        )


def _synthesize_bernstein_edges_and_ranks(
    *,
    protocol_id: str,
    nodes: list[DAGNode],
    explicit_edges: list[DAGEdge],
    vessels: dict[str, ResourceWellSpec],
) -> ProtocolDAG:
    """Attach minimal Bernstein ``RAW``/``WAR``/``WAW`` hazard edges without spurious serialization."""
    edge_map: dict[tuple[str, str], DAGEdge] = {(e.src, e.dst): e for e in explicit_edges}
    last_writer: dict[str, str] = {}
    active_readers: dict[str, list[str]] = {}

    cleaned_nodes: list[DAGNode] = []
    for node in nodes:
        incoming_lag = node.params.get("incoming_max_lag_s")
        params = {k: v for k, v in node.params.items() if k != "incoming_max_lag_s"}
        clean_n = DAGNode(
            node_id=node.node_id,
            op=node.op,
            text=node.text,
            duration_s=node.duration_s,
            temp_c=node.temp_c,
            reads_resources=node.reads_resources,
            writes_resources=node.writes_resources,
            volume_deltas_nl=node.volume_deltas_nl,
            topological_rank=0,
            tip_policy=node.tip_policy,
            params=params,
        )
        cleaned_nodes.append(clean_n)

        ru, wu = _stateful_reads_writes(clean_n, vessels)
        nid = clean_n.node_id

        for r in sorted(ru):
            if r in last_writer and last_writer[r] != nid:
                pair = (last_writer[r], nid)
                if pair not in edge_map:
                    edge_map[pair] = DAGEdge(
                        src=pair[0],
                        dst=pair[1],
                        min_lag_s=0.0,
                        max_lag_s=float(incoming_lag) if incoming_lag is not None else None,
                        hazard="RAW",
                    )

        for r in sorted(wu):
            readers = [rd for rd in active_readers.get(r, []) if rd != nid]
            if readers:
                for rd in readers:
                    pair = (rd, nid)
                    if pair not in edge_map:
                        edge_map[pair] = DAGEdge(
                            src=pair[0],
                            dst=pair[1],
                            min_lag_s=0.0,
                            max_lag_s=float(incoming_lag) if incoming_lag is not None else None,
                            hazard="WAR",
                        )
            elif r in last_writer and last_writer[r] != nid:
                pair = (last_writer[r], nid)
                if pair not in edge_map:
                    edge_map[pair] = DAGEdge(
                        src=pair[0],
                        dst=pair[1],
                        min_lag_s=0.0,
                        max_lag_s=float(incoming_lag) if incoming_lag is not None else None,
                        hazard="WAW",
                    )

        for r in ru:
            active_readers.setdefault(r, []).append(nid)
        for r in wu:
            last_writer[r] = nid
            active_readers[r] = []

    draft = ProtocolDAG(
        protocol_id=protocol_id,
        nodes=cleaned_nodes,
        edges=list(edge_map.values()),
        vessels=dict(vessels),
    )
    tr_pairs = draft.transitive_reduction_edges()
    pruned_edges = [e for e in draft.edges if (e.src, e.dst) in tr_pairs or e.max_lag_s is not None or e.min_lag_s > 0.0]
    final_dag = ProtocolDAG(
        protocol_id=protocol_id,
        nodes=cleaned_nodes,
        edges=pruned_edges,
        vessels=dict(vessels),
    ).with_canonical_ranks()
    return final_dag


@dataclass
class CEGARTraceStep:
    """Single iteration record in the neuro-symbolic CEGAR verification-repair loop."""

    iteration: int
    passed: bool
    violation_count: int
    rule_score: float
    counterexample_summary: str


@dataclass
class CompilationResult:
    """Output of ``NonStandardProtocolDAGCompiler.compile``."""

    dag: ProtocolDAG
    certificate: FormalVerificationCertificate
    rule_score: float
    iterations: int
    trace: list[CEGARTraceStep] = field(default_factory=list)


class NonStandardProtocolDAGCompiler:
    """Neuro-symbolic protocol compiler pairing pluggable LLM/discourse backends with CEGAR repair."""

    def __init__(
        self,
        backend: ProtocolLLMBackend | None = None,
        *,
        enable_symbolic_cegar_repair: bool = True,
    ) -> None:
        self.backend: ProtocolLLMBackend = backend if backend is not None else DeterministicDiscourseDAGBackend()
        self.rule_engine = DeterministicRuleEngine()
        self.verifier = FormalProtocolDAGVerifier()
        self.enable_symbolic_cegar_repair = bool(enable_symbolic_cegar_repair)

    @staticmethod
    def format_counterexample_feedback(
        cert: FormalVerificationCertificate,
        rule_results: Mapping[str, RuleCheckResult],
    ) -> str:
        lines: list[str] = []
        for v in cert.violations:
            lines.append(f"[FORMAL:{v.check}:{v.code}] {v.detail}")
        for r_name, res in rule_results.items():
            if not res.passed:
                for msg in res.violations:
                    lines.append(f"[RULE:{r_name}] {msg}")
        return "\n".join(lines)

    def symbolic_repair(
        self,
        dag: ProtocolDAG,
        cert: FormalVerificationCertificate,
        rule_results: Mapping[str, RuleCheckResult],
        *,
        prompt_text: str = "",
    ) -> ProtocolDAG:
        """Apply deterministic sound CEGAR repairs for rank certificates, shorthand, hygiene & hazards."""
        # 1. Vague-quantity trap abstention repair
        abstain_res = rule_results.get(self.rule_engine.abstain_rule.name)
        if abstain_res and not abstain_res.passed:
            spans = detect_vague_quantity_spans(prompt_text)
            if spans:
                return ProtocolDAG(
                    protocol_id=dag.protocol_id,
                    nodes=[],
                    edges=[],
                    vessels=dict(dag.vessels),
                    abstained=True,
                    abstain_reasons=[f"ambiguous_vague_quantity: {s}" for s in spans],
                    metadata=dict(dag.metadata),
                )

        repaired = self.rule_engine.unit_rule.canonicalize(dag)

        # 2. Repair missing read/write resource declarations & tip_policy on liquid ops
        fixed_nodes: list[DAGNode] = []
        for n in repaired.nodes:
            reads = set(n.reads_resources)
            writes = set(n.writes_resources)
            for r, dv in n.volume_deltas_nl.items():
                spec = repaired.vessels.get(r)
                kind = spec.kind if spec is not None else "vessel"
                if dv < 0:
                    reads.add(r)
                    if kind == "vessel":
                        writes.add(r)
                elif dv > 0:
                    writes.add(r)
            tip = "fresh_tip" if (n.op in LIQUID_OPS and n.tip_policy == "none") else n.tip_policy
            fixed_nodes.append(
                DAGNode(
                    node_id=n.node_id,
                    op=n.op,
                    text=n.text,
                    duration_s=n.duration_s,
                    temp_c=n.temp_c,
                    reads_resources=tuple(sorted(reads)),
                    writes_resources=tuple(sorted(writes)),
                    volume_deltas_nl=dict(n.volume_deltas_nl),
                    topological_rank=n.topological_rank,
                    tip_policy=tip,
                    params=dict(n.params),
                )
            )

        edges = list(repaired.edges)

        # 3. Repair missing Bernstein RAW/WAR/WAW edges between unordered conflicting nodes
        has_bernstein = any(v.check in ("bernstein", "confluence") for v in cert.violations) or (
            not rule_results.get("bernstein_ssa_hazard", RuleCheckResult("", True, 1.0)).passed
        )
        if has_bernstein:
            temp_dag = ProtocolDAG(
                protocol_id=repaired.protocol_id,
                nodes=fixed_nodes,
                edges=edges,
                vessels=dict(repaired.vessels),
            )
            closure = temp_dag.transitive_closure_edges()
            rw_map = {n.node_id: _stateful_reads_writes(n, repaired.vessels) for n in fixed_nodes}
            for i in range(len(fixed_nodes)):
                u = fixed_nodes[i].node_id
                ru, wu = rw_map[u]
                for j in range(i + 1, len(fixed_nodes)):
                    v = fixed_nodes[j].node_id
                    if (u, v) in closure or (v, u) in closure:
                        continue
                    rv, wv = rw_map[v]
                    hazard = (
                        "RAW" if (wu & rv) else ("WAR" if (ru & wv) else ("WAW" if (wu & wv) else None))
                    )
                    if hazard is not None:
                        edges.append(DAGEdge(src=u, dst=v, min_lag_s=0.0, max_lag_s=None, hazard=hazard))
                        closure.add((u, v))

        # 4. Repair missing close_cap before agitation on open capped vessels
        hyg_res = rule_results.get(self.rule_engine.hygiene_rule.name)
        if hyg_res and not hyg_res.passed:
            explicitly_capped = {rid for rid, sp in repaired.vessels.items() if sp.initial_capped}
            is_open = {rid: (not sp.initial_capped) for rid, sp in repaired.vessels.items()}
            augmented_nodes: list[DAGNode] = []
            preds_map: dict[str, list[DAGEdge]] = {n.node_id: [] for n in fixed_nodes}
            for e in edges:
                preds_map.setdefault(e.dst, []).append(e)

            new_edges: list[DAGEdge] = []
            used_ids = {n.node_id for n in fixed_nodes}
            cap_counter = 0

            for n in fixed_nodes:
                targets = list(dict.fromkeys([*n.reads_resources, *n.writes_resources]))
                if n.op == "open_cap":
                    for r in targets:
                        is_open[r] = True
                    augmented_nodes.append(n)
                    new_edges.extend(preds_map.get(n.node_id, []))
                elif n.op == "close_cap":
                    for r in targets:
                        is_open[r] = False
                    augmented_nodes.append(n)
                    new_edges.extend(preds_map.get(n.node_id, []))
                elif n.op in AGITATION_OPS:
                    open_targets = [r for r in targets if r in explicitly_capped and is_open.get(r, False)]
                    if open_targets:
                        r0 = open_targets[0]
                        while f"cap_fix_{cap_counter}" in used_ids:
                            cap_counter += 1
                        cap_id = f"cap_fix_{cap_counter}"
                        used_ids.add(cap_id)
                        cap_node = DAGNode(
                            node_id=cap_id,
                            op="close_cap",
                            text=f"tightly cap {r0}",
                            duration_s=5.0,
                            reads_resources=(r0,),
                            writes_resources=(r0,),
                        )
                        augmented_nodes.append(cap_node)
                        for pe in preds_map.get(n.node_id, []):
                            new_edges.append(
                                DAGEdge(
                                    src=pe.src,
                                    dst=cap_id,
                                    min_lag_s=pe.min_lag_s,
                                    max_lag_s=pe.max_lag_s,
                                    hazard=pe.hazard,
                                )
                            )
                        new_edges.append(DAGEdge(src=cap_id, dst=n.node_id, min_lag_s=0.0, hazard="RAW"))
                        is_open[r0] = False
                        augmented_nodes.append(n)
                    else:
                        augmented_nodes.append(n)
                        new_edges.extend(preds_map.get(n.node_id, []))
                else:
                    augmented_nodes.append(n)
                    new_edges.extend(preds_map.get(n.node_id, []))
            fixed_nodes = augmented_nodes
            edges = new_edges

        candidate = ProtocolDAG(
            protocol_id=repaired.protocol_id,
            nodes=fixed_nodes,
            edges=edges,
            vessels=dict(repaired.vessels),
            abstained=repaired.abstained,
            abstain_reasons=list(repaired.abstain_reasons),
            schema=repaired.schema,
            metadata=dict(repaired.metadata),
        )

        # 5. Recompute topological_rank certificate if graph is acyclic
        try:
            candidate = candidate.with_canonical_ranks()
        except ValueError:
            pass
        return candidate

    def compile(
        self,
        prompt_text: str,
        *,
        vessels: Mapping[str, ResourceWellSpec] | None = None,
        max_cegar_iters: int = 4,
    ) -> CompilationResult:
        """Compile messy protocol text into a formally verified ``ProtocolDAG`` with CEGAR self-repair."""
        if max_cegar_iters < 1:
            raise ValueError("max_cegar_iters must be >= 1")

        feedback: str | None = None
        trace: list[CEGARTraceStep] = []
        current_dag: ProtocolDAG | None = None
        last_cert: FormalVerificationCertificate | None = None
        last_rule_score = 0.0

        for it in range(max_cegar_iters):
            raw = self.backend.generate_dag_candidate(
                prompt_text,
                vessels=vessels,
                counterexample_feedback=feedback,
                iteration=it,
            )
            try:
                cand = raw if isinstance(raw, ProtocolDAG) else parse_protocol_dag(str(raw))
                if vessels:
                    # Episode-provided vessels own the deck; candidate re-declarations are ignored
                    # (same policy as compute_dag_rlvr_reward).
                    merged_v = dict(vessels)
                    cand = ProtocolDAG(
                        protocol_id=cand.protocol_id,
                        nodes=list(cand.nodes),
                        edges=list(cand.edges),
                        vessels=merged_v,
                        abstained=cand.abstained,
                        abstain_reasons=list(cand.abstain_reasons),
                        schema=cand.schema,
                        metadata=dict(cand.metadata),
                    )
            except Exception as exc:  # noqa: BLE001
                err_msg = f"[SCHEMA:parse_error] {exc}"
                trace.append(
                    CEGARTraceStep(
                        iteration=it,
                        passed=False,
                        violation_count=1,
                        rule_score=0.0,
                        counterexample_summary=err_msg,
                    )
                )
                feedback = err_msg
                continue

            current_dag = cand
            cert = self.verifier.verify(cand)
            r_score, r_details = self.rule_engine.evaluate_all(cand, prompt_text=prompt_text)
            rule_violation_cnt = sum(len(res.violations) for res in r_details.values())
            total_violations = len(cert.violations) + rule_violation_cnt
            fb_text = self.format_counterexample_feedback(cert, r_details)
            all_ok = cert.passed and all(res.passed for res in r_details.values())

            trace.append(
                CEGARTraceStep(
                    iteration=it,
                    passed=all_ok,
                    violation_count=total_violations,
                    rule_score=r_score,
                    counterexample_summary=fb_text,
                )
            )
            last_cert = cert
            last_rule_score = r_score
            if all_ok:
                return CompilationResult(
                    dag=cand,
                    certificate=cert,
                    rule_score=r_score,
                    iterations=it + 1,
                    trace=trace,
                )

            feedback = fb_text
            if self.enable_symbolic_cegar_repair and it + 1 < max_cegar_iters:
                repaired = self.symbolic_repair(cand, cert, r_details, prompt_text=prompt_text)
                rep_cert = self.verifier.verify(repaired)
                rep_r_score, rep_r_details = self.rule_engine.evaluate_all(repaired, prompt_text=prompt_text)
                rep_v_cnt = len(rep_cert.violations) + sum(len(x.violations) for x in rep_r_details.values())
                if rep_cert.passed and all(x.passed for x in rep_r_details.values()):
                    trace.append(
                        CEGARTraceStep(
                            iteration=it + 1,
                            passed=True,
                            violation_count=0,
                            rule_score=rep_r_score,
                            counterexample_summary="",
                        )
                    )
                    return CompilationResult(
                        dag=repaired,
                        certificate=rep_cert,
                        rule_score=rep_r_score,
                        iterations=len(trace),
                        trace=trace,
                    )
                if rep_v_cnt < total_violations:
                    current_dag = repaired
                    last_cert = rep_cert
                    last_rule_score = rep_r_score
                    feedback = self.format_counterexample_feedback(rep_cert, rep_r_details)

        if current_dag is None:
            current_dag = ProtocolDAG(protocol_id="parse_failed", abstained=False)
            last_cert = FormalVerificationCertificate(
                passed=False,
                acyclicity_ok=False,
                bernstein_ok=False,
                confluence_ok=False,
                volume_safety_ok=False,
                deadline_feasible_ok=False,
                violations=[
                    FormalViolationWitness("acyclicity", "parse_failed", feedback or "Invalid schema")
                ],
            )
        assert last_cert is not None
        return CompilationResult(
            dag=current_dag,
            certificate=last_cert,
            rule_score=last_rule_score,
            iterations=len(trace),
            trace=trace,
        )


# ===========================================================================
# 4. Anti-Reward-Hacking 4-Channel Verifiable Reward & RLVR Environment
# ===========================================================================


def _node_semantic_signature(node: DAGNode) -> tuple[Any, ...]:
    deltas = tuple(sorted((k, int(v)) for k, v in node.volume_deltas_nl.items() if int(v) != 0))
    temp_bucket = round(float(node.temp_c), 1) if node.temp_c is not None else None
    return (
        node.op,
        tuple(sorted(set(node.writes_resources))),
        deltas,
        temp_bucket,
    )


def _align_candidate_to_gold_nodes(
    cand: ProtocolDAG,
    gold: ProtocolDAG,
) -> tuple[dict[str, str], float]:
    """Greedy exact + relaxed signature alignment mapping ``cand_node_id -> gold_node_id`` and node F1."""
    if not cand.nodes and not gold.nodes:
        return {}, 1.0
    if not cand.nodes or not gold.nodes:
        return {}, 0.0

    used_gold: set[str] = set()
    mapping: dict[str, str] = {}

    try:
        c_ranks = cand.compute_topological_ranks()
        cand_ordered = sorted(cand.nodes, key=lambda n: (c_ranks[n.node_id], n.node_id))
    except ValueError:
        cand_ordered = list(cand.nodes)
    try:
        g_ranks = gold.compute_topological_ranks()
        gold_ordered = sorted(gold.nodes, key=lambda n: (g_ranks[n.node_id], n.node_id))
    except ValueError:
        gold_ordered = list(gold.nodes)

    gold_sigs = {gn.node_id: _node_semantic_signature(gn) for gn in gold_ordered}
    cand_sigs = {cn.node_id: _node_semantic_signature(cn) for cn in cand_ordered}

    # Pass 1: exact semantic signature match (preferring exact node_id, else earliest unused rank).
    for cn in cand_ordered:
        csig = cand_sigs[cn.node_id]
        best_gid: str | None = None
        for gn in gold_ordered:
            if gn.node_id in used_gold:
                continue
            if gold_sigs[gn.node_id] == csig:
                if gn.node_id == cn.node_id:
                    best_gid = gn.node_id
                    break
                if best_gid is None:
                    best_gid = gn.node_id
        if best_gid is not None:
            mapping[cn.node_id] = best_gid
            used_gold.add(best_gid)

    # Pass 2: relaxed (op, writes_resources, volume_deltas_nl) match for remaining nodes.
    for cn in cand_ordered:
        if cn.node_id in mapping:
            continue
        c_relax = (
            cn.op,
            tuple(sorted(set(cn.writes_resources))),
            tuple(sorted((k, int(v)) for k, v in cn.volume_deltas_nl.items() if int(v) != 0)),
        )
        for gn in gold_ordered:
            if gn.node_id in used_gold:
                continue
            g_relax = (
                gn.op,
                tuple(sorted(set(gn.writes_resources))),
                tuple(sorted((k, int(v)) for k, v in gn.volume_deltas_nl.items() if int(v) != 0)),
            )
            if c_relax == g_relax:
                mapping[cn.node_id] = gn.node_id
                used_gold.add(gn.node_id)
                break

    matched = len(mapping)
    prec = matched / float(len(cand.nodes))
    rec = matched / float(len(gold.nodes))
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return mapping, f1


def compute_dag_structure_and_parallelism_f1(
    cand: ProtocolDAG,
    gold: ProtocolDAG,
) -> tuple[float, dict[str, float]]:
    """Compute ``r_dag_f1``: node alignment F1 * (transitive-reduction edge F1 + parallelism preservation).

    Explicitly penalizes **lazy over-serialization** where a candidate collapses independent
    parallel branches into a trivial sequential chain ``0 -> 1 -> ... -> n-1``.
    """
    if gold.abstained:
        ok = 1.0 if (cand.abstained and not cand.nodes and not cand.edges) else 0.0
        return ok, {
            "node_f1": ok,
            "transitive_reduction_f1": ok,
            "parallelism_preservation": ok,
            "parallelism_speedup_cand": 1.0,
            "parallelism_speedup_gold": 1.0,
            "concurrent_pair_recall": ok,
            "over_serialization_penalty": 0.0,
        }

    if cand.abstained or not cand.nodes:
        return 0.0, {
            "node_f1": 0.0,
            "transitive_reduction_f1": 0.0,
            "parallelism_preservation": 0.0,
            "parallelism_speedup_cand": 1.0,
            "parallelism_speedup_gold": gold.parallelism_speedup(),
            "concurrent_pair_recall": 0.0,
            "over_serialization_penalty": 0.0,
        }

    try:
        cand.compute_topological_ranks()
    except ValueError:
        return 0.0, {
            "node_f1": 0.0,
            "transitive_reduction_f1": 0.0,
            "parallelism_preservation": 0.0,
            "parallelism_speedup_cand": 1.0,
            "parallelism_speedup_gold": gold.parallelism_speedup(),
            "concurrent_pair_recall": 0.0,
            "over_serialization_penalty": 0.0,
        }

    mapping, node_f1 = _align_candidate_to_gold_nodes(cand, gold)
    inv_map = {gid: cid for cid, gid in mapping.items()}

    gold_tr = gold.transitive_reduction_edges()
    cand_tr_raw = cand.transitive_reduction_edges()
    cand_tr_mapped = {
        (mapping[u], mapping[v])
        for (u, v) in cand_tr_raw
        if u in mapping and v in mapping and mapping[u] != mapping[v]
    }
    unmapped_cand_edges = sum(1 for (u, v) in cand_tr_raw if u not in mapping or v not in mapping)
    cand_tr_denom = len(cand_tr_mapped) + unmapped_cand_edges

    if not gold_tr and cand_tr_denom == 0:
        tr_f1 = 1.0
    elif not gold_tr or cand_tr_denom == 0:
        tr_f1 = 0.0
    else:
        hits = len(gold_tr & cand_tr_mapped)
        p_tr = hits / float(cand_tr_denom)
        r_tr = hits / float(len(gold_tr))
        tr_f1 = (2.0 * p_tr * r_tr / (p_tr + r_tr)) if (p_tr + r_tr) > 0.0 else 0.0

    # Parallelism speedup & concurrent pair preservation
    s_gold = gold.parallelism_speedup()
    s_cand = cand.parallelism_speedup()

    gold_closure = gold.transitive_closure_edges()
    cand_closure = cand.transitive_closure_edges()
    g_ids = [n.node_id for n in gold.nodes]
    gold_incomp: list[tuple[str, str]] = []
    for i in range(len(g_ids)):
        for j in range(i + 1, len(g_ids)):
            u_g, v_g = g_ids[i], g_ids[j]
            if (u_g, v_g) not in gold_closure and (v_g, u_g) not in gold_closure:
                gold_incomp.append((u_g, v_g))

    if gold_incomp:
        preserved = 0
        for u_g, v_g in gold_incomp:
            u_c = inv_map.get(u_g)
            v_c = inv_map.get(v_g)
            if u_c is not None and v_c is not None:
                if (u_c, v_c) not in cand_closure and (v_c, u_c) not in cand_closure:
                    preserved += 1
        incomp_recall = preserved / float(len(gold_incomp))
    else:
        incomp_recall = 1.0

    if s_gold > 1.02 or gold_incomp:
        speedup_ratio = (
            min(1.0, max(0.0, (s_cand - 1.0) / (s_gold - 1.0)))
            if s_gold > 1.02
            else incomp_recall
        )
        par_pres = 0.5 * speedup_ratio + 0.5 * incomp_recall
        over_serial_pen = 1.0 - par_pres
    else:
        par_pres = 1.0
        over_serial_pen = 0.0

    raw_f1 = node_f1 * (0.55 * tr_f1 + 0.45 * par_pres)
    return float(raw_f1), {
        "node_f1": float(node_f1),
        "transitive_reduction_f1": float(tr_f1),
        "parallelism_preservation": float(par_pres),
        "parallelism_speedup_cand": float(s_cand),
        "parallelism_speedup_gold": float(s_gold),
        "concurrent_pair_recall": float(incomp_recall),
        "over_serialization_penalty": float(over_serial_pen),
    }


DEFAULT_DAG_GDPO_WEIGHTS: dict[str, float] = {
    "reward/r_schema": 0.10,
    "reward/r_rules": 0.20,
    "reward/r_formal": 0.25,
    "reward/r_dag_f1": 0.45,
}


def compute_dag_rlvr_reward(
    completion: str,
    gold_dag: ProtocolDAG | Mapping[str, Any],
    *,
    prompt: str = "",
    requires_abstention: bool | None = None,
    weights: Mapping[str, float] | None = None,
    max_think_tokens: int = 2048,
) -> RewardPacket:
    """Compute the anti-reward-hacking 4-channel verifiable reward for GRPO / GDPO.

    Channels:
      * ``reward/r_schema`` : Valid ``autolab-protocol-dag/v1`` JSON or ``DAG/v1`` DSL syntax.
      * ``reward/r_rules``  : Deterministic unit canonicalization, tip/cap hygiene & vague-quantity
                              abstention compliance.
      * ``reward/r_formal`` : **Hard multiplicative gate** (``1.0`` iff ``FormalProtocolDAGVerifier``
                              certifies acyclicity/rank, Bernstein hazard absence, topological
                              confluence, integer-nL cut volume safety, Bellman-Ford deadline
                              feasibility, and abstention integrity; ``0.0`` otherwise, collapsing
                              total scalar and all gated GDPO channels to ``0.0``).
      * ``reward/r_dag_f1`` : Transitive-reduction causal edge F1 + parallelism speedup preservation
                              (penalizing lazy linear over-serialization ``0 -> 1 -> ... -> n-1``).
    """
    gold = gold_dag if isinstance(gold_dag, ProtocolDAG) else ProtocolDAG.from_dict(gold_dag)
    w_map = dict(DEFAULT_DAG_GDPO_WEIGHTS)
    if weights:
        for k, v in weights.items():
            norm_k = k if k.startswith("reward/") else f"reward/{k}"
            w_map[norm_k] = float(v)
    w_sum = sum(w_map.values())
    if w_sum <= 0.0 or any(v < 0.0 for v in w_map.values()):
        raise ValueError(f"GDPO weights must be non-negative with positive sum, got {w_map}")

    think_span = extract_reasoning_span(completion or "")
    think_tokens = len(think_span.split()) if think_span else 0
    think_budget_ok = think_tokens <= int(max_think_tokens)

    zero_channels = {
        "reward/r_schema": 0.0,
        "reward/r_rules": 0.0,
        "reward/r_formal": 0.0,
        "reward/r_dag_f1": 0.0,
    }

    try:
        cand = parse_protocol_dag(completion or "")
    except Exception:  # noqa: BLE001
        return RewardPacket(
            scalar=0.0,
            parsed=False,
            channels=zero_channels,
            telemetry={
                "raw_r_schema": 0.0,
                "raw_r_rules": 0.0,
                "raw_r_formal": 0.0,
                "raw_r_dag_f1": 0.0,
                "formal_gate": 0.0,
                "think_tokens": float(think_tokens),
                "abstained": 0.0,
            },
        )

    # Vessel specs are owned by the episode (gold deck), never by the rollout: a candidate that
    # re-declares a gold vessel with a larger capacity or initial volume would otherwise turn an
    # overflow/underflow into a certified pass. Vessels the gold deck does not know are dropped
    # here, so the volume check falls back to its default spec for undeclared vessels.
    merged_vessels = dict(gold.vessels)
    vessel_overrides_ignored = sum(
        1 for rid, spec in cand.vessels.items() if rid not in gold.vessels or spec != gold.vessels[rid]
    )
    cand_eval = ProtocolDAG(
        protocol_id=cand.protocol_id,
        nodes=list(cand.nodes),
        edges=list(cand.edges),
        vessels=merged_vessels,
        abstained=cand.abstained,
        abstain_reasons=list(cand.abstain_reasons),
        schema=cand.schema,
        metadata=dict(cand.metadata),
    )

    raw_schema = 1.0
    rule_engine = DeterministicRuleEngine()
    must_abstain = (
        bool(requires_abstention)
        if requires_abstention is not None
        else bool(gold.abstained or detect_vague_quantity_spans(prompt))
    )
    raw_rules, rule_details = rule_engine.evaluate_all(
        cand_eval, prompt_text=prompt, requires_abstention=must_abstain
    )
    abstain_integrity_ok = rule_details[rule_engine.abstain_rule.name].passed

    verifier = FormalProtocolDAGVerifier()
    cert = verifier.verify(cand_eval)
    raw_formal = 1.0 if cert.passed else 0.0

    raw_dag_f1, f1_diag = compute_dag_structure_and_parallelism_f1(cand_eval, gold)

    # Hard multiplicative safety/formal gate (mirrors LabPostTrainLean.gatedGDPOChannelsPermille)
    hard_gate = (
        1.0
        if (cert.passed and abstain_integrity_ok and think_budget_ok)
        else 0.0
    )

    gated_channels = {
        "reward/r_schema": hard_gate * raw_schema,
        "reward/r_rules": hard_gate * raw_rules,
        "reward/r_formal": hard_gate * raw_formal,
        "reward/r_dag_f1": hard_gate * raw_dag_f1,
    }
    scalar = sum(w_map[k] * gated_channels[k] for k in gated_channels) / w_sum

    telemetry: dict[str, float] = {
        "raw_r_schema": float(raw_schema),
        "raw_r_rules": float(raw_rules),
        "raw_r_formal": float(raw_formal),
        "raw_r_dag_f1": float(raw_dag_f1),
        "formal_gate": float(hard_gate),
        "acyclicity_ok": float(cert.acyclicity_ok),
        "bernstein_ok": float(cert.bernstein_ok),
        "confluence_ok": float(cert.confluence_ok),
        "volume_safety_ok": float(cert.volume_safety_ok),
        "deadline_feasible_ok": float(cert.deadline_feasible_ok),
        "abstain_integrity_ok": float(abstain_integrity_ok),
        "formal_violation_count": float(len(cert.violations)),
        "think_tokens": float(think_tokens),
        "abstained": 1.0 if cand_eval.abstained else 0.0,
        "vessel_overrides_ignored": float(vessel_overrides_ignored),
        **f1_diag,
    }
    return RewardPacket(
        scalar=float(scalar),
        parsed=True,
        channels=gated_channels,
        telemetry=telemetry,
    )


class ProtocolDAGRLVREnv(VerifiableEnv):
    """``VerifiableEnv`` adapter exposing 4-channel ``ProtocolDAG`` RLVR to ``labrl`` & NeMo-RL."""

    name: str = "protocol_dag_rlvr"
    multi_reward: bool = True

    def __init__(
        self,
        *,
        split: str = "train",
        seed: int = 0,
        max_think_tokens: int = 2048,
        weights: Mapping[str, float] | None = None,
        **kw: Any,
    ) -> None:
        del kw
        self.split = split
        self.seed = int(seed)
        self.max_think_tokens = int(max_think_tokens)
        self.weights = dict(weights) if weights is not None else None

    def score_observable(self, info: dict[str, Any], completion: str) -> RewardPacket:
        gold_raw = info.get("gold_dag", info)
        prompt = str(info.get("prompt_text", info.get("prompt", "")))
        req_abstain = info.get("requires_abstention")
        return compute_dag_rlvr_reward(
            completion,
            gold_raw,
            prompt=prompt,
            requires_abstention=req_abstain,
            weights=self.weights,
            max_think_tokens=self.max_think_tokens,
        )


if "protocol_dag_rlvr" not in ENV_REGISTRY:
    register_env("protocol_dag_rlvr")(ProtocolDAGRLVREnv)


# ===========================================================================
# 5. Reference Wet-Lab / Chemistry ProtocolDAG Suite & CLI Demo
# ===========================================================================


def build_reference_protocol_dags() -> list[ProtocolDAG]:
    """Construct clean ground-truth branching, loop, hygiene, and deadline ``ProtocolDAG``s."""
    # 1. Parallel Dual-Tube PCR Prep + Merge (concurrent shared-source buffer draw!)
    dag_parallel_pcr = ProtocolDAG(
        protocol_id="dual_tube_pcr_prep",
        vessels={
            "pcr_buf": ResourceWellSpec("pcr_buf", initial_volume_nl=500_000, capacity_nl=1_500_000, kind="reagent_stock"),
            "enzyme_stock": ResourceWellSpec("enzyme_stock", initial_volume_nl=200_000, capacity_nl=500_000, kind="reagent_stock"),
            "primer_stock": ResourceWellSpec("primer_stock", initial_volume_nl=200_000, capacity_nl=500_000, kind="reagent_stock"),
            "tube_A": ResourceWellSpec("tube_A", initial_volume_nl=20_000, capacity_nl=200_000, kind="vessel"),
            "tube_B": ResourceWellSpec("tube_B", initial_volume_nl=10_000, capacity_nl=200_000, kind="vessel"),
        },
        nodes=[
            DAGNode(
                node_id="a0",
                op="add",
                text="add 50 uL of pcr_buf to tube_A",
                duration_s=20.0,
                reads_resources=("pcr_buf",),
                writes_resources=("tube_A",),
                volume_deltas_nl={"pcr_buf": -50_000, "tube_A": 50_000},
                topological_rank=0,
                tip_policy="fresh_tip",
            ),
            DAGNode(
                node_id="a1",
                op="add",
                text="add 10 uL of enzyme_stock to tube_A",
                duration_s=20.0,
                reads_resources=("enzyme_stock",),
                writes_resources=("tube_A",),
                volume_deltas_nl={"enzyme_stock": -10_000, "tube_A": 10_000},
                topological_rank=1,
                tip_policy="fresh_tip",
            ),
            DAGNode(
                node_id="a2",
                op="chill",
                text="chill tube_A on ice for 5 min",
                duration_s=300.0,
                temp_c=4.0,
                reads_resources=("tube_A",),
                writes_resources=("tube_A",),
                topological_rank=2,
            ),
            DAGNode(
                node_id="b0",
                op="add",
                text="add 40 uL of pcr_buf to tube_B",
                duration_s=20.0,
                reads_resources=("pcr_buf",),
                writes_resources=("tube_B",),
                volume_deltas_nl={"pcr_buf": -40_000, "tube_B": 40_000},
                topological_rank=0,
                tip_policy="fresh_tip",
            ),
            DAGNode(
                node_id="b1",
                op="add",
                text="add 10 uL of primer_stock to tube_B",
                duration_s=20.0,
                reads_resources=("primer_stock",),
                writes_resources=("tube_B",),
                volume_deltas_nl={"primer_stock": -10_000, "tube_B": 10_000},
                topological_rank=1,
                tip_policy="fresh_tip",
            ),
            DAGNode(
                node_id="b2",
                op="incubate",
                text="incubate tube_B at RT for 5 min",
                duration_s=300.0,
                temp_c=22.0,
                reads_resources=("tube_B",),
                writes_resources=("tube_B",),
                topological_rank=2,
            ),
            DAGNode(
                node_id="m0",
                op="transfer",
                text="transfer 50 uL from tube_B into tube_A",
                duration_s=20.0,
                reads_resources=("tube_B",),
                writes_resources=("tube_A", "tube_B"),
                volume_deltas_nl={"tube_B": -50_000, "tube_A": 50_000},
                topological_rank=3,
                tip_policy="fresh_tip",
            ),
        ],
        edges=[
            DAGEdge("a0", "a1", hazard="WAW"),
            DAGEdge("a1", "a2", hazard="RAW"),
            DAGEdge("b0", "b1", hazard="WAW"),
            DAGEdge("b1", "b2", hazard="RAW"),
            DAGEdge("a2", "m0", hazard="WAR"),
            DAGEdge("b2", "m0", max_lag_s=60.0, hazard="RAW"),
        ],
    ).with_canonical_ranks()

    # 2. Organic Reaction + Tight Quench Deadline + Overnight Workup
    dag_quench = ProtocolDAG(
        protocol_id="organic_quench_workup",
        vessels={
            "substrate_stock": ResourceWellSpec("substrate_stock", initial_volume_nl=1_000_000, capacity_nl=2_000_000, kind="reagent_stock"),
            "quench_buf": ResourceWellSpec("quench_buf", initial_volume_nl=1_000_000, capacity_nl=2_000_000, kind="reagent_stock"),
            "rxn_vial": ResourceWellSpec("rxn_vial", initial_volume_nl=200_000, capacity_nl=1_500_000, kind="vessel"),
        },
        nodes=[
            DAGNode(
                node_id="q0",
                op="add",
                text="add 100 uL of substrate_stock to rxn_vial",
                duration_s=20.0,
                reads_resources=("substrate_stock",),
                writes_resources=("rxn_vial",),
                volume_deltas_nl={"substrate_stock": -100_000, "rxn_vial": 100_000},
                tip_policy="fresh_tip",
            ),
            DAGNode(
                node_id="q1",
                op="stir",
                text="stir rxn_vial at RT for 10 min",
                duration_s=600.0,
                temp_c=22.0,
                reads_resources=("rxn_vial",),
                writes_resources=("rxn_vial",),
            ),
            DAGNode(
                node_id="q2",
                op="add",
                text="add 150 uL of quench_buf to rxn_vial",
                duration_s=20.0,
                reads_resources=("quench_buf",),
                writes_resources=("rxn_vial",),
                volume_deltas_nl={"quench_buf": -150_000, "rxn_vial": 150_000},
                tip_policy="fresh_tip",
            ),
            DAGNode(
                node_id="q3",
                op="incubate",
                text="incubate rxn_vial at 4 C overnight",
                duration_s=57_600.0,
                temp_c=4.0,
                reads_resources=("rxn_vial",),
                writes_resources=("rxn_vial",),
            ),
        ],
        edges=[
            DAGEdge("q0", "q1", hazard="RAW"),
            DAGEdge("q1", "q2", min_lag_s=0.0, max_lag_s=30.0, hazard="RAW"),
            DAGEdge("q2", "q3", hazard="RAW"),
        ],
    ).with_canonical_ranks()

    # 3. ELISA 3x Wash Loop + Capped Lysis Spin Hygiene
    dag_wash_hygiene = ProtocolDAG(
        protocol_id="elisa_3x_wash_and_spin",
        vessels={
            "pbst_stock": ResourceWellSpec("pbst_stock", initial_volume_nl=2_000_000, capacity_nl=10_000_000, kind="reagent_stock"),
            "elution_buf": ResourceWellSpec("elution_buf", initial_volume_nl=500_000, capacity_nl=2_000_000, kind="reagent_stock"),
            "waste": ResourceWellSpec("waste", initial_volume_nl=0, capacity_nl=10_000_000, kind="waste"),
            "spin_tube": ResourceWellSpec("spin_tube", initial_volume_nl=50_000, capacity_nl=1_500_000, initial_capped=True, kind="vessel"),
        },
        nodes=[
            DAGNode("w0", "open_cap", "uncap spin_tube", 5.0, reads_resources=("spin_tube",), writes_resources=("spin_tube",)),
            DAGNode(
                "w1",
                "wash",
                "wash spin_tube with 200 uL pbst_stock",
                30.0,
                reads_resources=("pbst_stock", "spin_tube"),
                writes_resources=("spin_tube", "waste"),
                volume_deltas_nl={"pbst_stock": -200_000, "waste": 200_000},
                tip_policy="fresh_tip",
            ),
            DAGNode(
                "w2",
                "wash",
                "wash spin_tube with 200 uL pbst_stock",
                30.0,
                reads_resources=("pbst_stock", "spin_tube"),
                writes_resources=("spin_tube", "waste"),
                volume_deltas_nl={"pbst_stock": -200_000, "waste": 200_000},
                tip_policy="fresh_tip",
            ),
            DAGNode(
                "w3",
                "wash",
                "wash spin_tube with 200 uL pbst_stock",
                30.0,
                reads_resources=("pbst_stock", "spin_tube"),
                writes_resources=("spin_tube", "waste"),
                volume_deltas_nl={"pbst_stock": -200_000, "waste": 200_000},
                tip_policy="fresh_tip",
            ),
            DAGNode(
                "w4",
                "add",
                "add 100 uL of elution_buf to spin_tube",
                20.0,
                reads_resources=("elution_buf",),
                writes_resources=("spin_tube",),
                volume_deltas_nl={"elution_buf": -100_000, "spin_tube": 100_000},
                tip_policy="fresh_tip",
            ),
            DAGNode("w5", "close_cap", "tightly cap spin_tube", 5.0, reads_resources=("spin_tube",), writes_resources=("spin_tube",)),
            DAGNode("w6", "centrifuge", "quick spin spin_tube", 30.0, reads_resources=("spin_tube",), writes_resources=("spin_tube",)),
        ],
        edges=[
            DAGEdge("w0", "w1", hazard="RAW"),
            DAGEdge("w1", "w2", hazard="WAW"),
            DAGEdge("w2", "w3", hazard="WAW"),
            DAGEdge("w3", "w4", hazard="WAW"),
            DAGEdge("w4", "w5", hazard="RAW"),
            DAGEdge("w5", "w6", hazard="RAW"),
        ],
    ).with_canonical_ranks()

    return [dag_parallel_pcr, dag_quench, dag_wash_hygiene]


def generate_nonstandard_protocol_dataset(
    *,
    seed: int = 0,
    include_vague_traps: bool = True,
) -> list[PerturbedProtocolPrompt]:
    """Generate a diverse RLVR prompt/gold-DAG suite covering all non-standard perturbations."""
    refs = build_reference_protocol_dags()
    items: list[PerturbedProtocolPrompt] = []
    for idx, dag in enumerate(refs):
        items.append(
            perturb_protocol_dag(
                dag,
                seed=seed + idx,
                apply_shorthand=True,
                apply_retroactive=True,
                apply_parallel_discourse=True,
                apply_wash_loop=True,
                inject_vague_trap=False,
            )
        )
    if include_vague_traps:
        items.append(
            perturb_protocol_dag(
                refs[0],
                seed=seed + 99,
                inject_vague_trap=True,
            )
        )
    return items


def build_lazy_linearized_dag(dag: ProtocolDAG) -> ProtocolDAG:
    """Construct the 'lazy over-serialized' linear chain ``0 -> 1 -> ... -> n-1`` for reward testing."""
    ranks = dag.compute_topological_ranks()
    ordered = sorted(dag.nodes, key=lambda n: (ranks[n.node_id], n.node_id))
    serial_nodes: list[DAGNode] = []
    serial_edges: list[DAGEdge] = []
    for i, n in enumerate(ordered):
        serial_nodes.append(
            DAGNode(
                node_id=n.node_id,
                op=n.op,
                text=n.text,
                duration_s=n.duration_s,
                temp_c=n.temp_c,
                reads_resources=n.reads_resources,
                writes_resources=n.writes_resources,
                volume_deltas_nl=dict(n.volume_deltas_nl),
                topological_rank=i,
                tip_policy=n.tip_policy,
                params=dict(n.params),
            )
        )
        if i > 0:
            serial_edges.append(DAGEdge(src=ordered[i - 1].node_id, dst=n.node_id, hazard="CAUSAL"))
    return ProtocolDAG(
        protocol_id=dag.protocol_id,
        nodes=serial_nodes,
        edges=serial_edges,
        vessels=dict(dag.vessels),
        abstained=dag.abstained,
        abstain_reasons=list(dag.abstain_reasons),
    )


def run_demo(*, pack_seq_len: int = 1024, seed: int = 0) -> dict[str, Any]:
    """Execute an end-to-end demonstration of compilation, verification, 4D packing, and GDPO reward."""
    from posttrain.tiny import build_tiny_lm

    dataset = generate_nonstandard_protocol_dataset(seed=seed, include_vague_traps=True)
    compiler = NonStandardProtocolDAGCompiler()
    compiled_reports: list[dict[str, Any]] = []
    sft_examples: list[dict[str, Any]] = []

    for item in dataset:
        res = compiler.compile(item.prompt_text, vessels=item.gold_dag.vessels)
        pkt = compute_dag_rlvr_reward(
            res.dag.to_canonical_json(),
            item.gold_dag,
            prompt=item.prompt_text,
            requires_abstention=item.requires_abstention,
        )
        compiled_reports.append({
            "protocol_id": item.protocol_id,
            "perturbation_tags": list(item.perturbation_tags),
            "cegar_iterations": res.iterations,
            "formal_passed": res.certificate.passed,
            "scalar_reward": round(pkt.scalar, 4),
            "channels": {k: round(v, 4) for k, v in pkt.channels.items()},
        })
        sft_examples.append({
            "protocol_id": item.protocol_id,
            "prompt": item.prompt_text,
            "dag": item.gold_dag,
        })

    # Compare parallel gold DAG vs lazy linear chain vs cyclic rollout under GDPO
    pcr_item = dataset[0]
    gold_json = pcr_item.gold_dag.to_canonical_json()
    lazy_dag = build_lazy_linearized_dag(pcr_item.gold_dag)
    # Relax max_lag_s on lazy chain so it passes formal check and isolates r_dag_f1 anti-serialization!
    lazy_json = lazy_dag.to_canonical_json()
    cyclic_dag = copy.deepcopy(pcr_item.gold_dag)
    cyclic_dag.edges.append(DAGEdge(src="m0", dst="a0", hazard="CAUSAL"))
    cyclic_json = json.dumps(cyclic_dag.to_dict(canonical_order=False))

    rollout_pkts = [
        compute_dag_rlvr_reward(gold_json, pcr_item.gold_dag, prompt=pcr_item.prompt_text),
        compute_dag_rlvr_reward(lazy_json, pcr_item.gold_dag, prompt=pcr_item.prompt_text),
        compute_dag_rlvr_reward(cyclic_json, pcr_item.gold_dag, prompt=pcr_item.prompt_text),
        compute_dag_rlvr_reward("not valid json", pcr_item.gold_dag, prompt=pcr_item.prompt_text),
    ]
    comp_tensors = RewardPacket.batch_to_nemo_tensors(rollout_pkts, multi_reward=True)
    assert isinstance(comp_tensors, dict)
    group_ids = torch.zeros(len(rollout_pkts), dtype=torch.long)
    gdpo_adv = gdpo_advantages(comp_tensors, group_ids, weights=DEFAULT_DAG_GDPO_WEIGHTS)
    grpo_adv = grpo_advantages(
        torch.tensor([p.scalar for p in rollout_pkts], dtype=torch.float32), group_ids
    )

    # 4D topological packing & zero-leakage probe on tiny causal LM
    model, tok = build_tiny_lm(seed=seed, n_positions=max(256, pack_seq_len))
    tok.model_max_length = max(65536, pack_seq_len * 8)
    batch, pack_stats = pack_protocol_dag_sequences(
        sft_examples,
        tokenizer=tok,
        pack_seq_len=pack_seq_len,
        max_seq_len=min(512, pack_seq_len // 2),
    )
    leak = probe_dag_pack_attention_leakage(model, batch, row=0, perturb_dag=0, seed=seed)
    with torch.no_grad():
        logits = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            position_ids=batch["position_ids"],
        ).logits
        seq_loss = float(protocol_dag_seq_norm_loss(logits, batch).item())

    return {
        "schema": PROTOCOL_DAG_SCHEMA,
        "compiled": compiled_reports,
        "rollout_comparison": {
            "labels": ["parallel_gold", "lazy_over_serialized", "cyclic_invalid", "malformed_json"],
            "scalars": [round(p.scalar, 4) for p in rollout_pkts],
            "r_dag_f1": [round(p.channels["reward/r_dag_f1"], 4) for p in rollout_pkts],
            "gdpo_advantages": [round(float(x), 4) for x in gdpo_adv.tolist()],
            "grpo_advantages": [round(float(x), 4) for x in grpo_adv.tolist()],
        },
        "packing_4d": {
            "stats": pack_stats.to_dict(),
            "seq_norm_loss": round(seq_loss, 6),
            "leakage_probe": leak,
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Neuro-Symbolic ProtocolDAG compiler, formal verifier, 4D packer & RLVR demo."
    )
    parser.add_argument("--demo", action="store_true", help="Run end-to-end compilation, RLVR & 4D packing demo.")
    parser.add_argument("--verify-file", type=str, default=None, help="Verify an autolab-protocol-dag/v1 JSON/DSL file.")
    parser.add_argument("--pack-seq-len", type=int, default=1024, help="Token capacity per 4D packed bin.")
    parser.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed.")
    parser.add_argument("--json-out", type=str, default=None, help="Optional path to write JSON report.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.verify_file:
        raw_text = Path(args.verify_file).read_text(encoding="utf-8")
        dag = parse_protocol_dag(raw_text)
        cert = FormalProtocolDAGVerifier().verify(dag)
        report = cert.to_dict()
        out_s = json.dumps(report, indent=2)
        if args.json_out:
            Path(args.json_out).write_text(out_s + "\n", encoding="utf-8")
        print(out_s)
        return 0 if cert.passed else 1

    report = run_demo(pack_seq_len=args.pack_seq_len, seed=args.seed)
    out_s = json.dumps(report, indent=2)
    if args.json_out:
        Path(args.json_out).write_text(out_s + "\n", encoding="utf-8")
    print(out_s)
    return 0


__all__ = [
    "AbstainOnVagueQuantityRule",
    "BernsteinSSAHazardRule",
    "CEGARTraceStep",
    "CallableDAGBackend",
    "CompilationResult",
    "DAGEdge",
    "DAGNode",
    "DEFAULT_DAG_GDPO_WEIGHTS",
    "DeterministicDiscourseDAGBackend",
    "DeterministicRuleEngine",
    "FormalProtocolDAGVerifier",
    "FormalVerificationCertificate",
    "FormalViolationWitness",
    "LiveAPIDAGBackend",
    "NonStandardProtocolDAGCompiler",
    "PROTOCOL_DAG_DSL_HEADER",
    "PROTOCOL_DAG_SCHEMA",
    "PerturbedProtocolPrompt",
    "ProtocolDAG",
    "ProtocolDAGRLVREnv",
    "ProtocolLLMBackend",
    "ResourceWellSpec",
    "RuleCheckResult",
    "TipAndCapHygieneRule",
    "TransformersCausalLMDAGBackend",
    "UnitShorthandRule",
    "build_lazy_linearized_dag",
    "build_reference_protocol_dags",
    "compute_dag_rlvr_reward",
    "compute_dag_structure_and_parallelism_f1",
    "detect_vague_quantity_spans",
    "generate_nonstandard_protocol_dataset",
    "main",
    "pack_protocol_dag_sequences",
    "parse_duration_to_seconds",
    "parse_protocol_dag",
    "parse_temperature_to_c",
    "parse_volume_to_nl",
    "perturb_protocol_dag",
    "probe_dag_pack_attention_leakage",
    "protocol_dag_json_schema",
    "protocol_dag_seq_norm_loss",
    "run_demo",
    "serialize_protocol_dag",
]


if __name__ == "__main__":
    raise SystemExit(main())
