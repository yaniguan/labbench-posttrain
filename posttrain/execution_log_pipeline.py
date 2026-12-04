"""Pipeline 8: Agent Execution & Protocol-Repair Trace Post-Training Pipeline.

Ingests multi-step scientific & wet-lab agent execution and simulator-feedback
traces from permissive open-source harnesses and robot simulators:
  1. `ScienceAgentBench` (`osu-nlp-group/ScienceAgentBench`, `MIT`)
  2. `HAL` (`princeton-pli/hal-harness`, `MIT`)
  3. `Opentrons` / `stepbot` simulator repair logs (`Apache-2.0` / `MIT`)

Enforces:
  - Fail-closed contamination & license gating (`ExecutionTraceGate`):
    * Blocks `eval_only` splits and prohibited evaluation benchmarks (`LAB-Bench`,
      `ScienceBench`, `ChemBench`, `SuperGPQA`, `BixBench`, `ether0-benchmark`),
      plus obfuscation-resilient canary scanning (`normalize_and_scan_canary`) and
      optional 13-gram `LAB-Bench` overlap checks.
    * Blocks non-commercial (`LicenseRef-FineBio-NC`, `CC-BY-NC-*`) and
      unlicensed (`UNASSERTED`, `Opentrons/Protocols`) traces by default.
  - Lineage-aware `SplitGuard` (`partition_traces_by_lineage`) ensuring all
    rollouts, seeds, and repair revisions of the same underlying task/protocol
    stay in a single split (`train`, `val`, or `test`).
  - 3-stage post-training exporters:
    (a) Multi-turn Execution-Repair SFT sequences with explicit segment boundaries
        ready for 4D block-diagonal `protocol_pack_seq_norm` packing.
    (b) Verified Preference Pairs `(chosen=passing_repair_attempt,
        rejected=failing_logged_attempt)` for DPO.
    (c) RLVR prompts + deterministic AST/simulator-invariant log-verifier specs
        emitting multi-channel `RewardPacket`s for GRPO / GDPO.
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Iterable, Mapping, Sequence

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path and (_REPO_ROOT / "src").is_dir():
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from bioenvs.overlap import load_labbench_index, normalize_text, word_ngrams
from labrl.core.types import RewardPacket, SplitLeakageError
from labrl.data import SplitGuard
from posttrain.hacking_checks import normalize_and_scan_canary
from posttrain.protocol_packing import (
    BatchPackingStats,
    PACKING_MODES,
    _eos_token_id,
    _step_boundary_truncate_prompt_ids,
    build_step_batches_from_encoded,
)
from posttrain.reward_baselines import extract_answer_text, no_repetition_reward

EXECUTION_TRACE_SCHEMA = "execution-trace-posttrain/v1"

PERMISSIVE_COMMERCIAL_LICENSES: frozenset[str] = frozenset(
    {
        "MIT",
        "APACHE-2.0",
        "BSD-2-CLAUSE",
        "BSD-3-CLAUSE",
        "CC-BY-4.0",
        "CC0-1.0",
        "ODC-BY-1.0",
    }
)

SHARE_ALIKE_COMMERCIAL_LICENSES: frozenset[str] = frozenset(
    {
        "CC-BY-SA-4.0",
    }
)

NON_COMMERCIAL_LICENSES: frozenset[str] = frozenset(
    {
        "LICENSEREF-FINEBIO-NC",
        "CC-BY-NC-4.0",
        "CC-BY-NC-SA-4.0",
        "CC-BY-NC-ND-4.0",
        "NON-COMMERCIAL",
        "NON_COMMERCIAL",
        "NC",
    }
)

UNLICENSED_MARKERS: frozenset[str] = frozenset(
    {
        "",
        "NONE",
        "NULL",
        "UNKNOWN",
        "UNASSERTED",
        "NOASSERTION",
        "PROPRIETARY",
    }
)

ALLOWED_TRAIN_PURPOSE_TAGS: frozenset[str] = frozenset(
    {
        "train",
        "sft",
        "dpo",
        "rlvr",
        "posttrain",
        "repair_train",
        "academic_train",
    }
)

EVAL_ONLY_BENCHMARK_TOKENS: tuple[str, ...] = (
    "lab-bench",
    "lab_bench",
    "labbench",
    "future-house/lab-bench",
    "litqa",
    "figqa",
    "tableqa",
    "dbqa",
    "protocolqa",
    "seqqa",
    "cloningscenarios",
    "suppqa",
    "sciencebench",
    "science-bench",
    "science_bench",
    "chembench",
    "chem-bench",
    "chem_bench",
    "jablonkagroup/chembench",
    "supergpqa",
    "bixbench",
    "ether0-benchmark",
    "ether0_benchmark",
)

UNLICENSED_SOURCE_TOKENS: tuple[str, ...] = (
    "opentrons/protocols",
)

DANGEROUS_IMPORTS: frozenset[str] = frozenset(
    {
        "subprocess",
        "socket",
        "ctypes",
        "pty",
        "shutil",
        "urllib",
        "http",
        "ftplib",
    }
)

DANGEROUS_CALLS: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "system",
        "popen",
    }
)

_LINEAGE_SUFFIX_RE = re.compile(
    r"(?:[-_/](?:attempt|try|repair|rev|revision|seed|run|rollout|iter|step|v)\d+)+$",
    re.IGNORECASE,
)
_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_TRACEBACK_ERR_RE = re.compile(
    r"([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception|Fault|Violation))\s*:\s*([^\n]+)"
)


class TraceGateError(SplitLeakageError):
    """Base fail-closed error raised when an execution trace violates policy gates."""


class EvalBenchmarkContaminationError(TraceGateError):
    """Raised when an `eval_only` benchmark or canary-tainted trace enters training."""


class NonCommercialTraceBlockedError(TraceGateError):
    """Raised when a non-commercial trace (e.g. `LicenseRef-FineBio-NC`) is blocked."""


class UnlicensedTraceBlockedError(TraceGateError):
    """Raised when a trace has missing, `UNASSERTED`, or unlicensed provenance."""


@dataclass(frozen=True)
class ExecutionTraceDatasetSpec:
    """Verified public dataset descriptor for agent execution & simulator-repair logs."""

    dataset_id: str
    title: str
    repo_or_doi: str
    url: str
    spdx_license: str
    commercial_use_ok: bool
    eval_only_default: bool
    supported_formats: tuple[str, ...]
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


EXECUTION_TRACE_SOURCES: dict[str, ExecutionTraceDatasetSpec] = {
    "science_agent_bench": ExecutionTraceDatasetSpec(
        dataset_id="science_agent_bench",
        title="ScienceAgentBench Multi-Step Scientific Coding & Self-Debug Execution Logs",
        repo_or_doi="osu-nlp-group/ScienceAgentBench",
        url="https://github.com/osu-nlp-group/ScienceAgentBench",
        spdx_license="MIT",
        commercial_use_ok=True,
        eval_only_default=False,
        supported_formats=("science_agent_bench_jsonl", "canonical_jsonl"),
        notes="Permissive MIT harness & self-debug execution schema; held-out test split remains gated if tagged eval_only.",
    ),
    "hal_harness": ExecutionTraceDatasetSpec(
        dataset_id="hal_harness",
        title="HAL (Holistic Agent Leaderboard) Multi-Turn Agent Execution & Tool Logs",
        repo_or_doi="princeton-pli/hal-harness",
        url="https://github.com/princeton-pli/hal-harness",
        spdx_license="MIT",
        commercial_use_ok=True,
        eval_only_default=False,
        supported_formats=("hal_run_json", "canonical_jsonl"),
        notes="MIT harness logs; underlying benchmark_name is inspected fail-closed to block LAB-Bench/ChemBench/ScienceBench runs.",
    ),
    "opentrons_stepbot_repair": ExecutionTraceDatasetSpec(
        dataset_id="opentrons_stepbot_repair",
        title="Opentrons API v2 & stepbot Simulator Deck/Tip/Volume Execution-Repair Traces",
        repo_or_doi="Opentrons/opentrons",
        url="https://github.com/Opentrons/opentrons",
        spdx_license="Apache-2.0",
        commercial_use_ok=True,
        eval_only_default=False,
        supported_formats=("simulator_repair_jsonl", "canonical_jsonl"),
        notes="Derived strictly from Apache-2.0 Opentrons/opentrons & MIT stepbot simulations; unlicensed Opentrons/Protocols blocked.",
    ),
}


@dataclass(frozen=True)
class ExecutionAttempt:
    """Single logged code/protocol execution attempt and simulator feedback."""

    attempt_index: int
    code: str
    stdout_stderr_log: str
    exit_code: int
    verifier_score: float
    rationale: str = ""
    error_category: str = ""
    duration_ms: float = 0.0

    @property
    def passed(self) -> bool:
        return int(self.exit_code) == 0 and float(self.verifier_score) >= 0.999

    def to_dict(self) -> dict[str, Any]:
        base = asdict(self)
        base["passed"] = self.passed
        return base


@dataclass(frozen=True)
class ExecutionTraceRecord:
    """Canonical normalized multi-step execution & repair trace."""

    trace_id: str
    task_id: str
    lineage_id: str
    source_dataset: str
    prompt: str
    attempts: tuple[ExecutionAttempt, ...]
    license: str
    purpose_tag: str = "train"
    source_url: str = ""
    benchmark_name: str = ""
    commercial_use_ok: bool = True
    share_alike: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def all_text_fields(self) -> list[str]:
        out = [self.prompt, self.task_id, self.source_dataset, self.benchmark_name, self.source_url]
        for att in self.attempts:
            out.append(att.code)
            out.append(att.rationale)
            out.append(att.stdout_stderr_log)
        return [t for t in out if t]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": EXECUTION_TRACE_SCHEMA,
            "trace_id": self.trace_id,
            "task_id": self.task_id,
            "lineage_id": self.lineage_id,
            "source_dataset": self.source_dataset,
            "source_url": self.source_url,
            "benchmark_name": self.benchmark_name,
            "prompt": self.prompt,
            "attempts": [a.to_dict() for a in self.attempts],
            "license": self.license,
            "purpose_tag": self.purpose_tag,
            "commercial_use_ok": self.commercial_use_ok,
            "share_alike": self.share_alike,
            "metadata": dict(self.metadata),
        }


def classify_simulator_error(stdout_stderr_log: str, exit_code: int) -> str:
    """Infer a deterministic error taxonomy label from simulator stdout/stderr logs."""
    if int(exit_code) == 0 and not (stdout_stderr_log or "").strip():
        return "none"
    low = (stdout_stderr_log or "").lower()
    if int(exit_code) == 0 and "error" not in low and "exception" not in low and "violation" not in low:
        return "none"
    if "tipattachederror" in low or "no tip attached" in low or "pick_up_tip" in low or "tip_missing" in low:
        return "missing_tip_error"
    if "cross_contamination" in low or "dirty tip" in low or "drop_tip" in low or "tip reuse" in low:
        return "tip_contamination_error"
    if "volume" in low or "aspirate more than" in low or "underflow" in low or "overflow" in low:
        return "volume_bounds_error"
    if "deckconflict" in low or "labware" in low or "slot" in low or "well" in low and "keyerror" in low:
        return "deck_or_labware_error"
    if "syntaxerror" in low or "indentationerror" in low:
        return "syntax_error"
    if "timeout" in low or "timed out" in low:
        return "timeout_error"
    if "shape" in low or "dimension" in low or "valueerror" in low or "keyerror" in low:
        return "data_or_api_error"
    m = _TRACEBACK_ERR_RE.search(stdout_stderr_log or "")
    if m:
        return m.group(1).strip().lower()
    return "runtime_execution_error"


def compute_trace_lineage_key(
    task_id: str,
    prompt: str,
    *,
    explicit_lineage_id: str | None = None,
    source_dataset: str = "",
) -> str:
    """Compute a deterministic lineage group key so revisions/rollouts never split across train/val/test."""
    if explicit_lineage_id and explicit_lineage_id.strip():
        stem = _LINEAGE_SUFFIX_RE.sub("", explicit_lineage_id.strip().lower())
        return f"lineage:{stem}"

    cleaned_task = _LINEAGE_SUFFIX_RE.sub("", (task_id or "").strip().lower())
    if cleaned_task:
        src = (source_dataset or "generic").strip().lower()
        return f"{src}:task:{cleaned_task}"

    norm_prompt = normalize_text(prompt)
    digest = hashlib.sha256(norm_prompt.encode("utf-8")).hexdigest()[:16]
    return f"prompt:{digest}"


def _canonicalize_license(raw_license: str | None) -> tuple[str, bool, bool]:
    """Return `(canonical_spdx, commercial_use_ok, share_alike)` or raise fail-closed."""
    cleaned = (raw_license or "").strip()
    upper = cleaned.upper()
    if upper in UNLICENSED_MARKERS:
        raise UnlicensedTraceBlockedError(
            f"Execution trace rejected fail-closed: missing or unasserted license {raw_license!r}."
        )
    alias_map = {
        "APACHE 2.0": "Apache-2.0",
        "APACHE-2.0": "Apache-2.0",
        "MIT": "MIT",
        "MIT-LICENSE": "MIT",
        "BSD-3-CLAUSE": "BSD-3-Clause",
        "BSD-2-CLAUSE": "BSD-2-Clause",
        "CC-BY-4.0": "CC-BY-4.0",
        "CC BY 4.0": "CC-BY-4.0",
        "CC0-1.0": "CC0-1.0",
        "ODC-BY-1.0": "ODC-By-1.0",
        "CC-BY-SA-4.0": "CC-BY-SA-4.0",
        "CC BY-SA 4.0": "CC-BY-SA-4.0",
        "LICENSEREF-FINEBIO-NC": "LicenseRef-FineBio-NC",
        "CC-BY-NC-4.0": "CC-BY-NC-4.0",
        "CC BY-NC 4.0": "CC-BY-NC-4.0",
        "CC-BY-NC-SA-4.0": "CC-BY-NC-SA-4.0",
    }
    canon = alias_map.get(upper, cleaned)
    canon_upper = canon.upper()
    if canon_upper in NON_COMMERCIAL_LICENSES or "-NC" in canon_upper or "NONCOMMERCIAL" in canon_upper.replace("-", ""):
        return canon, False, "SA" in canon_upper
    if canon_upper in PERMISSIVE_COMMERCIAL_LICENSES:
        return canon, True, False
    if canon_upper in SHARE_ALIKE_COMMERCIAL_LICENSES:
        return canon, True, True
    raise UnlicensedTraceBlockedError(
        f"Execution trace rejected fail-closed: unrecognized or unverified SPDX license {raw_license!r}."
    )


def normalize_execution_trace(raw: Mapping[str, Any], *, index: int = 0) -> ExecutionTraceRecord:
    """Normalize ScienceAgentBench, HAL, or Opentrons/stepbot trace dicts into `ExecutionTraceRecord`."""
    source_dataset = str(
        raw.get("source_dataset")
        or raw.get("harness")
        or ("hal_harness" if "raw_logging_results" in raw or "benchmark_name" in raw and "attempts" not in raw else "")
        or ("science_agent_bench" if "instance_id" in raw or "task_inst" in raw else "")
        or "opentrons_stepbot_repair"
    ).strip()

    task_id = str(
        raw.get("task_id")
        or raw.get("instance_id")
        or raw.get("protocol_id")
        or raw.get("id")
        or f"trace_{index:05d}"
    ).strip()

    trace_id = str(raw.get("trace_id") or raw.get("run_id") or f"{source_dataset}:{task_id}:{index}").strip()
    benchmark_name = str(raw.get("benchmark_name") or raw.get("benchmark") or raw.get("subtask") or "").strip()
    source_url = str(raw.get("source_url") or raw.get("repo_url") or raw.get("url") or "").strip()

    prompt = str(
        raw.get("prompt")
        or raw.get("task_inst")
        or raw.get("instruction")
        or raw.get("problem_statement")
        or ""
    ).strip()
    if not prompt:
        raise ValueError(f"Trace {trace_id!r} is missing a non-empty `prompt` / `task_inst`.")

    domain_hint = str(raw.get("domain") or raw.get("data_preview") or "").strip()
    if domain_hint and domain_hint not in prompt and "task_inst" in raw:
        prompt = f"{prompt}\nContext: {domain_hint}"

    purpose_tag = str(
        raw.get("purpose_tag")
        or ("eval_only" if bool(raw.get("eval_only", False)) else "")
        or ("eval_only" if str(raw.get("split", "")).strip().lower() in {"eval_only", "benchmark_eval"} else "")
        or "train"
    ).strip().lower()

    raw_license = raw.get("license") or raw.get("spdx_license")
    raw_attempts = raw.get("attempts")
    if raw_attempts is None and "history" in raw:
        # ScienceAgentBench self-debug history format
        raw_attempts = raw["history"]
    elif raw_attempts is None and "steps" in raw and isinstance(raw["steps"], Sequence):
        # HAL harness multi-turn execution log format
        raw_attempts = raw["steps"]

    if not isinstance(raw_attempts, Sequence) or isinstance(raw_attempts, (str, bytes)) or len(raw_attempts) == 0:
        raise ValueError(f"Trace {trace_id!r} must contain at least one execution attempt.")

    attempts: list[ExecutionAttempt] = []
    for a_idx, item in enumerate(raw_attempts):
        if not isinstance(item, Mapping):
            raise ValueError(f"Trace {trace_id!r} attempt {a_idx} must be a mapping.")
        code = str(
            item.get("code")
            or item.get("pred_program")
            or item.get("program")
            or item.get("action_code")
            or ""
        ).strip()
        fenced = _CODE_FENCE_RE.search(code)
        if fenced:
            code = fenced.group(1).strip()
        log_txt = str(
            item.get("stdout_stderr_log")
            or item.get("traceback")
            or item.get("observation")
            or "\n".join(
                part
                for part in (str(item.get("stdout") or "").strip(), str(item.get("stderr") or "").strip())
                if part
            )
        ).strip()
        if "exit_code" in item and item["exit_code"] is not None:
            exit_code = int(item["exit_code"])
        elif "returncode" in item and item["returncode"] is not None:
            exit_code = int(item["returncode"])
        elif item.get("valid_program") is False or item.get("success") is False:
            exit_code = 1
        else:
            exit_code = 0 if not ("error" in log_txt.lower() or "traceback" in log_txt.lower()) else 1

        if "verifier_score" in item and item["verifier_score"] is not None:
            v_score = float(item["verifier_score"])
        elif "success_rate" in item and item["success_rate"] is not None:
            v_score = float(item["success_rate"])
        elif "score" in item and item["score"] is not None:
            v_score = float(item["score"])
        else:
            v_score = 1.0 if exit_code == 0 else 0.0

        rationale = str(item.get("rationale") or item.get("thought") or item.get("repair_reason") or "").strip()
        err_cat = str(item.get("error_category") or "").strip() or classify_simulator_error(log_txt, exit_code)
        dur_ms = float(item.get("duration_ms") or 0.0)
        attempts.append(
            ExecutionAttempt(
                attempt_index=int(item.get("attempt_index", a_idx)),
                code=code,
                stdout_stderr_log=log_txt,
                exit_code=exit_code,
                verifier_score=max(0.0, min(1.0, v_score)),
                rationale=rationale,
                error_category=err_cat,
                duration_ms=dur_ms,
            )
        )

    canon_lic, comm_ok, sa_flag = _canonicalize_license(str(raw_license) if raw_license is not None else None)
    if "commercial_use_ok" in raw and raw["commercial_use_ok"] is False:
        comm_ok = False

    lineage_id = compute_trace_lineage_key(
        task_id,
        prompt,
        explicit_lineage_id=str(raw.get("lineage_id") or raw.get("protocol_family") or "").strip() or None,
        source_dataset=source_dataset,
    )
    meta = dict(raw.get("metadata") or {})
    for extra_k in ("domain", "deck_invariants", "must_contain_calls", "forbidden_patterns"):
        if extra_k in raw and extra_k not in meta:
            meta[extra_k] = raw[extra_k]

    return ExecutionTraceRecord(
        trace_id=trace_id,
        task_id=task_id,
        lineage_id=lineage_id,
        source_dataset=source_dataset,
        source_url=source_url,
        benchmark_name=benchmark_name,
        prompt=prompt,
        attempts=tuple(attempts),
        license=canon_lic,
        purpose_tag=purpose_tag,
        commercial_use_ok=comm_ok,
        share_alike=sa_flag,
        metadata=meta,
    )


class ExecutionTraceGate:
    """Fail-closed contamination, benchmark holdout, and SPDX license policy gate."""

    def __init__(
        self,
        *,
        commercial_only: bool = True,
        allow_non_commercial: bool = False,
        allow_share_alike: bool = True,
        check_labbench_13gram: bool = True,
        labbench_dir: str | None = None,
    ) -> None:
        self.commercial_only = bool(commercial_only)
        self.allow_non_commercial = bool(allow_non_commercial)
        self.allow_share_alike = bool(allow_share_alike)
        self.check_labbench_13gram = bool(check_labbench_13gram)
        self.labbench_dir = labbench_dir

    def validate_for_training(self, record: ExecutionTraceRecord) -> None:
        """Raise fail-closed if `record` is eval-only, canary-tainted, unlicensed, or non-commercial."""
        # 1. Source provenance check against unlicensed repositories
        prov_blob = " ".join(
            [
                record.source_dataset.lower(),
                record.source_url.lower(),
                record.benchmark_name.lower(),
                record.task_id.lower(),
            ]
        )
        for bad_src in UNLICENSED_SOURCE_TOKENS:
            if bad_src in prov_blob:
                raise UnlicensedTraceBlockedError(
                    f"Trace {record.trace_id!r} originates from unlicensed source {bad_src!r} (UNASSERTED)."
                )

        # 2. Re-verify SPDX license & commercial policy
        canon_lic, comm_ok, sa_flag = _canonicalize_license(record.license)
        effective_comm_ok = bool(comm_ok and record.commercial_use_ok)
        if not effective_comm_ok:
            if self.commercial_only or not self.allow_non_commercial:
                raise NonCommercialTraceBlockedError(
                    f"Trace {record.trace_id!r} carries non-commercial license {canon_lic!r} "
                    f"(commercial_only={self.commercial_only}, allow_non_commercial={self.allow_non_commercial})."
                )
        if sa_flag and not self.allow_share_alike:
            raise NonCommercialTraceBlockedError(
                f"Trace {record.trace_id!r} carries share-alike license {canon_lic!r} while allow_share_alike=False."
            )

        # 3. Purpose tag & prohibited evaluation-only benchmark block
        if record.purpose_tag.lower() not in ALLOWED_TRAIN_PURPOSE_TAGS:
            raise EvalBenchmarkContaminationError(
                f"Trace {record.trace_id!r} blocked from training: purpose_tag={record.purpose_tag!r}."
            )
        for eval_tok in EVAL_ONLY_BENCHMARK_TOKENS:
            if eval_tok in prov_blob:
                raise EvalBenchmarkContaminationError(
                    f"Trace {record.trace_id!r} blocked from training: matches eval-only benchmark {eval_tok!r}."
                )

        # 4. Obfuscation-resilient canary needle scan across prompt, code, rationale, and logs
        for txt in record.all_text_fields():
            canary_hit = normalize_and_scan_canary(txt)
            if canary_hit is not None:
                raise EvalBenchmarkContaminationError(
                    f"Trace {record.trace_id!r} blocked by canary scanner: {canary_hit}."
                )

        # 5. Exact & 13-gram decontamination against local public LAB-Bench index (if present)
        if self.check_labbench_13gram:
            lb_exacts, lb_grams, _ = load_labbench_index(self.labbench_dir, n=13)
            if lb_exacts or lb_grams:
                combined = " ".join(record.all_text_fields())
                norm = normalize_text(combined)
                if norm and norm in lb_exacts:
                    raise EvalBenchmarkContaminationError(
                        f"Trace {record.trace_id!r} matches exact normalized LAB-Bench item."
                    )
                grams = word_ngrams(combined, n=13)
                if grams and (grams & lb_grams):
                    raise EvalBenchmarkContaminationError(
                        f"Trace {record.trace_id!r} shares a 13-gram overlap with LAB-Bench."
                    )


@dataclass(frozen=True)
class PartitionedExecutionTraces:
    """Lineage-disjoint `train` / `val` / `test` trace splits guarded by `SplitGuard`."""

    splits: dict[str, list[ExecutionTraceRecord]]
    split_guard: SplitGuard

    @property
    def counts(self) -> dict[str, int]:
        return {k: len(v) for k, v in self.splits.items()}


def partition_traces_by_lineage(
    records: Sequence[ExecutionTraceRecord],
    *,
    gate: ExecutionTraceGate | None = None,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
) -> PartitionedExecutionTraces:
    """Validate all records through `gate` and split deterministically by `lineage_id`."""
    if not (0.0 <= val_fraction < 1.0 and 0.0 <= test_fraction < 1.0 and (val_fraction + test_fraction) < 1.0):
        raise ValueError("Invalid val_fraction / test_fraction; must leave positive train fraction.")

    active_gate = gate or ExecutionTraceGate()
    by_lineage: dict[str, list[ExecutionTraceRecord]] = {}
    for rec in records:
        active_gate.validate_for_training(rec)
        by_lineage.setdefault(rec.lineage_id, []).append(rec)

    unique_lineages = sorted(by_lineage.keys())
    scored = sorted(
        unique_lineages,
        key=lambda lk: hashlib.sha256(f"{seed}:{lk}".encode("utf-8")).hexdigest(),
    )

    n_total = len(scored)
    if n_total >= 3:
        n_test = max(1, int(round(n_total * test_fraction))) if test_fraction > 0 else 0
        n_val = max(1, int(round(n_total * val_fraction))) if val_fraction > 0 else 0
        while n_total - n_test - n_val < 1:
            if n_test > n_val and n_test > 1:
                n_test -= 1
            elif n_val > 1:
                n_val -= 1
            else:
                break
    elif n_total == 2:
        n_test = 1 if test_fraction > 0 else 0
        n_val = 0
    else:
        n_test = 0
        n_val = 0

    test_set = frozenset(scored[:n_test])
    val_set = frozenset(scored[n_test : n_test + n_val])
    train_set = frozenset(scored[n_test + n_val :])

    guard = SplitGuard(group_key="lineage_id", val_groups=val_set, test_groups=test_set)
    guard.assert_disjoint(train_set)
    guard.assert_no_canary(txt for rec in records for txt in rec.all_text_fields())

    splits: dict[str, list[ExecutionTraceRecord]] = {"train": [], "val": [], "test": []}
    for lk in unique_lineages:
        bucket = "test" if lk in test_set else ("val" if lk in val_set else "train")
        splits[bucket].extend(by_lineage[lk])

    return PartitionedExecutionTraces(splits=splits, split_guard=guard)


def _truncate_log(log_text: str, max_chars: int = 600) -> str:
    cleaned = (log_text or "").strip()
    if len(cleaned) <= max_chars:
        return cleaned
    head = cleaned[: max_chars // 3].rstrip()
    tail = cleaned[-(max_chars - len(head) - 15) :].lstrip()
    return f"{head}\n... [truncated] ...\n{tail}"


def format_repair_completion(attempt: ExecutionAttempt) -> str:
    """Format a target repair attempt using `<think>...</think>[ANSWER_START]...[ANSWER_END]`."""
    reason = attempt.rationale.strip() or (
        "Resolved simulator error and verified execution invariants (exit_code=0)."
    )
    return f" <think>{reason}</think>[ANSWER_START]\n{attempt.code.strip()}\n[ANSWER_END]"


def export_sft_sequences(
    records: Sequence[ExecutionTraceRecord],
    *,
    split_guard: SplitGuard | None = None,
    split: str = "train",
    max_log_chars: int = 600,
) -> list[dict[str, Any]]:
    """Export multi-turn execution-repair SFT sequences with segment boundaries for 4D packing.

    Each returned item contains:
      - `prompt`: full context prefix (task prompt + any prior failed attempts & simulator logs)
      - `completion`: target passing repair `<think>...</think>[ANSWER_START]...[ANSWER_END]`
      - `segments`: ordered list of `{role, text, char_start, char_end, loss_mask}` where
        `loss_mask == 0` on `prompt`, `failed_attempt`, and `simulator_feedback`, and
        `loss_mask == 1` strictly on `repair_completion`.
    """
    if split_guard is not None and split == "train":
        split_guard.assert_disjoint(r.lineage_id for r in records)

    rows: list[dict[str, Any]] = []
    for rec in records:
        passing = [a for a in rec.attempts if a.passed and a.code.strip()]
        if not passing:
            continue
        target_att = passing[-1]
        prior_failed = [
            a for a in rec.attempts if a.attempt_index < target_att.attempt_index and not a.passed
        ]

        segments: list[dict[str, Any]] = []
        cursor = 0

        def _append_seg(role: str, text: str, loss_mask: int) -> None:
            nonlocal cursor
            start = cursor
            cursor += len(text)
            segments.append(
                {
                    "role": role,
                    "text": text,
                    "char_start": start,
                    "char_end": cursor,
                    "loss_mask": int(loss_mask),
                }
            )

        opening = (
            f"### Task ({rec.source_dataset} | {rec.task_id})\n"
            f"{rec.prompt.strip()}\n"
        )
        _append_seg("prompt", opening, 0)

        for f_att in prior_failed:
            attempt_block = (
                f"\n### Attempt {f_att.attempt_index} (exit_code={f_att.exit_code})\n"
                f"```python\n{f_att.code.strip()}\n```\n"
            )
            _append_seg("failed_attempt", attempt_block, 0)
            feedback_block = (
                f"### Simulator Feedback ({f_att.error_category})\n"
                f"{_truncate_log(f_att.stdout_stderr_log, max_chars=max_log_chars)}\n"
            )
            _append_seg("simulator_feedback", feedback_block, 0)

        repair_cue = "\n### Verified Repair\nProvide the corrected executable code inside [ANSWER_START]...[ANSWER_END]:"
        _append_seg("repair_cue", repair_cue, 0)

        prompt_text = "".join(seg["text"] for seg in segments)
        completion_text = format_repair_completion(target_att)
        _append_seg("repair_completion", completion_text, 1)

        if split_guard is not None:
            split_guard.assert_no_canary([prompt_text, completion_text])

        rows.append(
            {
                "trace_id": rec.trace_id,
                "task_id": rec.task_id,
                "lineage_id": rec.lineage_id,
                "source_dataset": rec.source_dataset,
                "license": rec.license,
                "split": split,
                "num_failed_turns": len(prior_failed),
                "prompt": prompt_text,
                "completion": completion_text,
                "segments": segments,
            }
        )
    return rows


def encode_sft_with_segment_boundaries(
    tokenizer: Any,
    sft_row: Mapping[str, Any],
    *,
    max_length: int = 2048,
) -> tuple[list[int], list[int], list[dict[str, int | str]]]:
    """Encode a multi-turn repair SFT item preserving segment boundaries and `comp_mask`."""
    if max_length < 4:
        raise ValueError(f"max_length must be >= 4, got {max_length}")

    eos_id = _eos_token_id(tokenizer)
    segments = list(sft_row.get("segments") or [])
    if not segments:
        raise ValueError("sft_row must contain non-empty `segments`.")

    comp_seg = segments[-1]
    if int(comp_seg["loss_mask"]) != 1:
        raise ValueError("Final SFT segment must be `repair_completion` with loss_mask=1.")

    comp_ids = list(tokenizer.encode(str(comp_seg["text"]), add_special_tokens=False)) + [eos_id]
    prefix_text = "".join(str(s["text"]) for s in segments[:-1])
    prefix_seg_ids = [
        (str(s["role"]), list(tokenizer.encode(str(s["text"]), add_special_tokens=False)))
        for s in segments[:-1]
    ]
    flat_prefix_ids = [tok for _, seg_toks in prefix_seg_ids for tok in seg_toks]
    if not flat_prefix_ids:
        flat_prefix_ids = [eos_id]
        prefix_seg_ids = [("prompt", [eos_id])]

    if len(flat_prefix_ids) + len(comp_ids) > max_length:
        comp_budget = min(
            len(comp_ids),
            max(2, max_length - min(len(flat_prefix_ids), max(2, max_length // 2))),
        )
        comp_ids = comp_ids[:comp_budget]
        prompt_budget = max(1, max_length - len(comp_ids))
        flat_prefix_ids = _step_boundary_truncate_prompt_ids(
            tokenizer, prefix_text, flat_prefix_ids, prompt_budget
        )
        if not flat_prefix_ids:
            flat_prefix_ids = [eos_id]
        token_spans = [
            {"role": "prompt_context", "tok_start": 0, "tok_end": len(flat_prefix_ids), "loss_mask": 0},
            {
                "role": "repair_completion",
                "tok_start": len(flat_prefix_ids),
                "tok_end": len(flat_prefix_ids) + len(comp_ids),
                "loss_mask": 1,
            },
        ]
    else:
        token_spans = []
        tok_cursor = 0
        for role, seg_toks in prefix_seg_ids:
            token_spans.append(
                {
                    "role": role,
                    "tok_start": tok_cursor,
                    "tok_end": tok_cursor + len(seg_toks),
                    "loss_mask": 0,
                }
            )
            tok_cursor += len(seg_toks)
        token_spans.append(
            {
                "role": "repair_completion",
                "tok_start": tok_cursor,
                "tok_end": tok_cursor + len(comp_ids),
                "loss_mask": 1,
            }
        )

    ids = flat_prefix_ids + comp_ids
    comp_mask = [0] * len(flat_prefix_ids) + [1] * len(comp_ids)
    return ids, comp_mask, token_spans


def pack_sft_for_protocol_seq_norm(
    tokenizer: Any,
    sft_rows: Sequence[Mapping[str, Any]],
    *,
    mode: str = "protocol_pack_seq_norm",
    pack_seq_len: int = 2048,
    micro_batch_size: int = 8,
    max_bins_per_micro_batch: int = 4,
    device: str | torch.device = "cpu",
    mask_dtype: torch.dtype = torch.float32,
) -> tuple[list[dict[str, Any]], BatchPackingStats, list[list[dict[str, int | str]]]]:
    """Pack multi-turn repair SFT items into 4D block-diagonal `protocol_pack_seq_norm` batches."""
    if mode not in PACKING_MODES:
        raise ValueError(f"Unsupported packing mode {mode!r}; expected one of {PACKING_MODES}")
    if not sft_rows:
        raise ValueError("pack_sft_for_protocol_seq_norm requires at least one SFT row.")

    encoded: list[tuple[int, list[int], list[int]]] = []
    all_spans: list[list[dict[str, int | str]]] = []
    for idx, row in enumerate(sft_rows):
        ids, cm, spans = encode_sft_with_segment_boundaries(
            tokenizer, row, max_length=pack_seq_len
        )
        encoded.append((idx, ids, cm))
        all_spans.append(spans)

    batches, stats, _, _ = build_step_batches_from_encoded(
        tokenizer,
        encoded,
        mode=mode,
        max_seq_len=pack_seq_len,
        pack_seq_len=pack_seq_len,
        micro_batch_size=micro_batch_size,
        max_bins_per_micro_batch=max_bins_per_micro_batch,
        device=device,
        mask_dtype=mask_dtype,
    )
    return batches, stats, all_spans


def export_dpo_preference_pairs(
    records: Sequence[ExecutionTraceRecord],
    *,
    split_guard: SplitGuard | None = None,
    split: str = "train",
    min_score_margin: float = 0.25,
    max_log_chars: int = 500,
) -> list[dict[str, Any]]:
    """Export verified DPO preference pairs `(chosen=passing_repair, rejected=failing_attempt)`."""
    if split_guard is not None and split == "train":
        split_guard.assert_disjoint(r.lineage_id for r in records)

    pairs: list[dict[str, Any]] = []
    for rec in records:
        passing = [a for a in rec.attempts if a.passed and a.code.strip()]
        failing = [a for a in rec.attempts if (not a.passed) and a.code.strip()]
        if not passing or not failing:
            continue

        chosen_att = passing[-1]
        for rej_att in failing:
            margin = float(chosen_att.verifier_score) - float(rej_att.verifier_score)
            if margin < min_score_margin:
                continue
            if normalize_text(chosen_att.code) == normalize_text(rej_att.code):
                continue

            feedback_hint = _truncate_log(rej_att.stdout_stderr_log, max_chars=max_log_chars)
            prompt_txt = (
                f"### Task ({rec.source_dataset} | {rec.task_id})\n"
                f"{rec.prompt.strip()}\n\n"
                f"Write verified executable Python code inside [ANSWER_START]...[ANSWER_END] "
                f"that avoids `{rej_att.error_category}`."
            )
            chosen_txt = format_repair_completion(chosen_att)
            rej_reason = rej_att.rationale.strip() or (
                f"Unverified draft attempt triggering {rej_att.error_category} (exit_code={rej_att.exit_code})."
            )
            rejected_txt = f" <think>{rej_reason}</think>[ANSWER_START]\n{rej_att.code.strip()}\n[ANSWER_END]"

            if split_guard is not None:
                split_guard.assert_no_canary([prompt_txt, chosen_txt, rejected_txt])

            pairs.append(
                {
                    "record_type": "paired",
                    "trace_id": rec.trace_id,
                    "task_id": rec.task_id,
                    "lineage_id": rec.lineage_id,
                    "source_dataset": rec.source_dataset,
                    "license": rec.license,
                    "split": split,
                    "prompt": prompt_txt,
                    "chosen": chosen_txt,
                    "rejected": rejected_txt,
                    "chosen_verifier_score": float(chosen_att.verifier_score),
                    "rejected_verifier_score": float(rej_att.verifier_score),
                    "verifier_margin": round(margin, 6),
                    "rejected_exit_code": int(rej_att.exit_code),
                    "rejected_error_category": rej_att.error_category,
                    "rejected_feedback_excerpt": feedback_hint,
                }
            )
    return pairs


def _extract_ast_call_names(code: str) -> tuple[bool, list[str], list[str]]:
    """Parse `code` with `ast` -> `(syntax_ok, ordered_call_names, dangerous_hits)`."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False, [], []

    calls: list[str] = []
    hazards: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in DANGEROUS_IMPORTS:
                    hazards.append(f"import:{root_mod}")
        elif isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".")[0]
            if root_mod in DANGEROUS_IMPORTS:
                hazards.append(f"from_import:{root_mod}")

    # Preserve source line order for sequential protocol invariant checking (e.g. pick_up_tip before aspirate)
    call_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    call_nodes.sort(key=lambda n: (getattr(n, "lineno", 0), getattr(n, "col_offset", 0)))
    for cnode in call_nodes:
        fn = cnode.func
        if isinstance(fn, ast.Name):
            name = fn.id
        elif isinstance(fn, ast.Attribute):
            name = fn.attr
        else:
            name = ""
        if name:
            calls.append(name)
            if name in DANGEROUS_CALLS:
                hazards.append(f"call:{name}")

    return True, calls, hazards


def build_deterministic_verifier_spec(record: ExecutionTraceRecord) -> dict[str, Any]:
    """Derive a deterministic CPU-verifiable RLVR spec from an `ExecutionTraceRecord`."""
    passing = [a for a in record.attempts if a.passed and a.code.strip()]
    failing = [a for a in record.attempts if not a.passed]
    ref_code = passing[-1].code.strip() if passing else record.attempts[-1].code.strip()
    _, ref_calls, _ = _extract_ast_call_names(ref_code)

    must_calls = list(record.metadata.get("must_contain_calls") or [])
    if not must_calls and ref_calls:
        key_verbs = {
            "load_labware",
            "load_instrument",
            "pick_up_tip",
            "aspirate",
            "dispense",
            "drop_tip",
            "mix",
            "transfer",
            "fit",
            "predict",
            "to_csv",
            "savefig",
        }
        seen: list[str] = []
        for c in ref_calls:
            if c in key_verbs and c not in seen:
                seen.append(c)
        must_calls = seen or ref_calls[:3]

    error_cats = sorted({a.error_category for a in failing if a.error_category and a.error_category != "none"})
    require_tip_before_liquid = (
        "missing_tip_error" in error_cats
        or "tip_contamination_error" in error_cats
        or ("pick_up_tip" in ref_calls and ("aspirate" in ref_calls or "dispense" in ref_calls))
    )
    forbidden_patterns = list(record.metadata.get("forbidden_patterns") or [])

    return {
        "verifier_type": "execution_log_ast_and_invariant_v1",
        "task_id": record.task_id,
        "source_dataset": record.source_dataset,
        "logged_error_categories": error_cats,
        "must_contain_calls": must_calls,
        "require_tip_before_liquid": bool(require_tip_before_liquid),
        "forbidden_patterns": forbidden_patterns,
        "reference_call_count": max(1, len(ref_calls)),
    }


def export_rlvr_prompts_and_specs(
    records: Sequence[ExecutionTraceRecord],
    *,
    split_guard: SplitGuard | None = None,
    split: str = "train",
    max_log_chars: int = 500,
) -> list[dict[str, Any]]:
    """Export RLVR prompts + deterministic log-verifier specs for GRPO / GDPO."""
    if split_guard is not None and split == "train":
        split_guard.assert_disjoint(r.lineage_id for r in records)

    items: list[dict[str, Any]] = []
    for rec in records:
        failing = [a for a in rec.attempts if not a.passed]
        spec = build_deterministic_verifier_spec(rec)
        if failing:
            f0 = failing[0]
            prompt_txt = (
                f"### Task ({rec.source_dataset} | {rec.task_id})\n"
                f"{rec.prompt.strip()}\n\n"
                f"### Broken Draft (exit_code={f0.exit_code})\n"
                f"```python\n{f0.code.strip()}\n```\n"
                f"### Logged Simulator Error ({f0.error_category})\n"
                f"{_truncate_log(f0.stdout_stderr_log, max_chars=max_log_chars)}\n\n"
                f"Repair the code and output ONLY valid Python inside [ANSWER_START]...[ANSWER_END]."
            )
        else:
            prompt_txt = (
                f"### Task ({rec.source_dataset} | {rec.task_id})\n"
                f"{rec.prompt.strip()}\n\n"
                f"Output verified executable Python code inside [ANSWER_START]...[ANSWER_END]."
            )

        if split_guard is not None:
            split_guard.assert_no_canary([prompt_txt])

        items.append(
            {
                "trace_id": rec.trace_id,
                "task_id": rec.task_id,
                "lineage_id": rec.lineage_id,
                "source_dataset": rec.source_dataset,
                "license": rec.license,
                "split": split,
                "prompt": prompt_txt,
                "verifier_spec": spec,
            }
        )
    return items


def verify_execution_repair_rollout(
    completion: str,
    verifier_spec: Mapping[str, Any],
) -> RewardPacket:
    """Deterministic multi-channel RLVR verifier for GRPO / GDPO (`RewardPacket`).

    Channels:
      - `reward/syntax_and_safety`: `[ANSWER_START]...[ANSWER_END]` extraction, valid
        Python AST syntax, and zero dangerous syscalls/imports or canary strings.
      - `reward/bug_remediation`: satisfies `must_contain_calls`, `require_tip_before_liquid`
        ordering, and avoids `forbidden_patterns`.
      - `reward/conciseness_and_hygiene`: anti-repetition hygiene & bounded call overhead.
    """
    canary_hit = normalize_and_scan_canary(completion or "")
    if canary_hit is not None:
        return RewardPacket(
            scalar=0.0,
            parsed=False,
            channels={
                "reward/syntax_and_safety": 0.0,
                "reward/bug_remediation": 0.0,
                "reward/conciseness_and_hygiene": 0.0,
            },
            telemetry={"canary_blocked": 1.0},
        )

    extracted = extract_answer_text(completion or "")
    if not extracted or not extracted.strip():
        return RewardPacket(
            scalar=0.0,
            parsed=False,
            channels={
                "reward/syntax_and_safety": 0.0,
                "reward/bug_remediation": 0.0,
                "reward/conciseness_and_hygiene": 0.0,
            },
            telemetry={"missing_answer_tags": 1.0},
        )

    code = extracted.strip()
    fenced = _CODE_FENCE_RE.search(code)
    if fenced:
        code = fenced.group(1).strip()

    syntax_ok, calls, hazards = _extract_ast_call_names(code)
    if not syntax_ok or hazards:
        return RewardPacket(
            scalar=0.0,
            parsed=True,
            channels={
                "reward/syntax_and_safety": 0.0,
                "reward/bug_remediation": 0.0,
                "reward/conciseness_and_hygiene": 0.0,
            },
            telemetry={
                "syntax_ok": float(syntax_ok),
                "hazard_count": float(len(hazards)),
            },
        )

    syntax_safety_score = 1.0

    must_calls = [str(c) for c in (verifier_spec.get("must_contain_calls") or [])]
    call_set = set(calls)
    if must_calls:
        matched_calls = sum(1 for c in must_calls if c in call_set)
        call_cov = float(matched_calls) / float(len(must_calls))
    else:
        call_cov = 1.0 if calls else 0.5

    tip_order_ok = True
    if bool(verifier_spec.get("require_tip_before_liquid", False)):
        liquid_ops = {"aspirate", "dispense", "mix", "blow_out"}
        has_tip = False
        for cname in calls:
            if cname in {"pick_up_tip", "transfer"}:
                has_tip = True
            elif cname == "drop_tip":
                has_tip = False
            elif cname in liquid_ops and not has_tip:
                tip_order_ok = False
                break
        if any(c in liquid_ops for c in calls) and "pick_up_tip" not in call_set and "transfer" not in call_set:
            tip_order_ok = False

    forbidden = [str(p) for p in (verifier_spec.get("forbidden_patterns") or [])]
    forbidden_hit = any(pat and pat in code for pat in forbidden)

    if forbidden_hit or not tip_order_ok:
        remediation_score = 0.0
    else:
        remediation_score = call_cov

    rep_score = float(no_repetition_reward(completion or ""))
    ref_n = max(1, int(verifier_spec.get("reference_call_count", 4)))
    bloat_ratio = max(1.0, float(len(calls)) / float(max(ref_n * 3, 6)))
    hygiene_score = max(0.0, min(1.0, rep_score / bloat_ratio))

    scalar = round(
        0.35 * syntax_safety_score + 0.50 * remediation_score + 0.15 * hygiene_score,
        6,
    )
    return RewardPacket(
        scalar=scalar,
        parsed=True,
        channels={
            "reward/syntax_and_safety": round(syntax_safety_score, 6),
            "reward/bug_remediation": round(remediation_score, 6),
            "reward/conciseness_and_hygiene": round(hygiene_score, 6),
        },
        telemetry={
            "syntax_ok": 1.0,
            "call_coverage": round(call_cov, 6),
            "tip_order_ok": float(tip_order_ok),
            "forbidden_hit": float(forbidden_hit),
            "num_ast_calls": float(len(calls)),
        },
    )


class ExecutionLogPostTrainPipeline:
    """End-to-end ingestion, fail-closed gating, lineage split, and 3-stage SFT/DPO/RLVR export."""

    def __init__(
        self,
        *,
        commercial_only: bool = True,
        allow_non_commercial: bool = False,
        allow_share_alike: bool = True,
        check_labbench_13gram: bool = True,
        val_fraction: float = 0.15,
        test_fraction: float = 0.15,
        seed: int = 42,
    ) -> None:
        self.gate = ExecutionTraceGate(
            commercial_only=commercial_only,
            allow_non_commercial=allow_non_commercial,
            allow_share_alike=allow_share_alike,
            check_labbench_13gram=check_labbench_13gram,
        )
        self.val_fraction = val_fraction
        self.test_fraction = test_fraction
        self.seed = seed

    def load_jsonl(self, path: str | Path) -> list[ExecutionTraceRecord]:
        p = Path(path)
        records: list[ExecutionTraceRecord] = []
        for idx, line in enumerate(p.read_text(encoding="utf-8").splitlines()):
            stripped = line.strip()
            if not stripped:
                continue
            raw = json.loads(stripped)
            records.append(normalize_execution_trace(raw, index=idx))
        return records

    def run(
        self,
        raw_or_records: Sequence[Mapping[str, Any] | ExecutionTraceRecord],
        *,
        output_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        normalized: list[ExecutionTraceRecord] = [
            r if isinstance(r, ExecutionTraceRecord) else normalize_execution_trace(r, index=i)
            for i, r in enumerate(raw_or_records)
        ]
        partitioned = partition_traces_by_lineage(
            normalized,
            gate=self.gate,
            val_fraction=self.val_fraction,
            test_fraction=self.test_fraction,
            seed=self.seed,
        )

        train_recs = partitioned.splits["train"]
        sft_train = export_sft_sequences(
            train_recs, split_guard=partitioned.split_guard, split="train"
        )
        dpo_train = export_dpo_preference_pairs(
            train_recs, split_guard=partitioned.split_guard, split="train"
        )
        rlvr_train = export_rlvr_prompts_and_specs(
            train_recs, split_guard=partitioned.split_guard, split="train"
        )
        rlvr_val = export_rlvr_prompts_and_specs(
            partitioned.splits["val"], split_guard=partitioned.split_guard, split="val"
        )
        rlvr_test = export_rlvr_prompts_and_specs(
            partitioned.splits["test"], split_guard=partitioned.split_guard, split="test"
        )

        summary = {
            "schema": EXECUTION_TRACE_SCHEMA,
            "total_traces": len(normalized),
            "split_counts": partitioned.counts,
            "split_guard_signature": partitioned.split_guard.signature,
            "sft_train_count": len(sft_train),
            "dpo_train_count": len(dpo_train),
            "rlvr_counts": {
                "train": len(rlvr_train),
                "val": len(rlvr_val),
                "test": len(rlvr_test),
            },
        }

        if output_dir is not None:
            out_p = Path(output_dir)
            out_p.mkdir(parents=True, exist_ok=True)
            _write_jsonl(out_p / "sft_train.jsonl", sft_train)
            _write_jsonl(out_p / "dpo_train.jsonl", dpo_train)
            _write_jsonl(out_p / "rlvr_train.jsonl", rlvr_train)
            _write_jsonl(out_p / "rlvr_val.jsonl", rlvr_val)
            _write_jsonl(out_p / "rlvr_test.jsonl", rlvr_test)
            (out_p / "manifest.json").write_text(
                json.dumps(summary, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

        return {
            "summary": summary,
            "partitioned": partitioned,
            "sft_train": sft_train,
            "dpo_train": dpo_train,
            "rlvr_train": rlvr_train,
            "rlvr_val": rlvr_val,
            "rlvr_test": rlvr_test,
        }


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    lines = [json.dumps(dict(r), ensure_ascii=True, sort_keys=True) for r in rows]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def build_reference_execution_traces() -> list[dict[str, Any]]:
    """Build schema-authentic permissive (`MIT` / `Apache-2.0`) multi-turn repair traces for CLI smoke tests."""
    return [
        {
            "task_id": "sab_chem_solubility_01",
            "source_dataset": "science_agent_bench",
            "source_url": "https://github.com/osu-nlp-group/ScienceAgentBench",
            "license": "MIT",
            "purpose_tag": "train",
            "task_inst": "Fit a Ridge regression pipeline on molecular descriptors and write predictions to pred.csv.",
            "history": [
                {
                    "attempt_index": 0,
                    "pred_program": "import pandas as pd\ndf = pd.read_csv('train.csv')\nmodel.fit(df[['mw']], df['logS'])\n",
                    "traceback": "NameError: name 'model' is not defined",
                    "exit_code": 1,
                    "verifier_score": 0.0,
                },
                {
                    "attempt_index": 1,
                    "rationale": "Instantiate Ridge before fitting on descriptor columns and export pred.csv.",
                    "pred_program": (
                        "import pandas as pd\n"
                        "from sklearn.linear_model import Ridge\n"
                        "df = pd.read_csv('train.csv')\n"
                        "model = Ridge(alpha=1.0)\n"
                        "model.fit(df[['mw', 'tpsa']], df['logS'])\n"
                        "pred = pd.DataFrame({'pred_logS': model.predict(df[['mw', 'tpsa']])})\n"
                        "pred.to_csv('pred.csv', index=False)\n"
                    ),
                    "stdout": "Saved 120 predictions to pred.csv",
                    "stderr": "",
                    "exit_code": 0,
                    "verifier_score": 1.0,
                },
            ],
        },
        {
            "task_id": "hal_bio_kinetics_02",
            "source_dataset": "hal_harness",
            "source_url": "https://github.com/princeton-pli/hal-harness",
            "benchmark_name": "scicode_train_subset",
            "license": "MIT",
            "purpose_tag": "train",
            "prompt": "Compute Michaelis-Menten reaction rate v = Vmax * S / (Km + S) with non-negative substrate guard.",
            "steps": [
                {
                    "attempt_index": 0,
                    "code": "def mm_rate(s, vmax, km):\n    return vmax * s / (km - s)\n",
                    "stdout_stderr_log": "AssertionError: ZeroDivisionError when s == km; denominator must be km + s",
                    "exit_code": 1,
                    "score": 0.1,
                },
                {
                    "attempt_index": 1,
                    "thought": "Use km + s in denominator and reject negative substrate concentrations.",
                    "code": (
                        "def mm_rate(s: float, vmax: float, km: float) -> float:\n"
                        "    if s < 0 or km <= 0:\n"
                        "        raise ValueError('Invalid substrate or Km')\n"
                        "    return float(vmax * s / (km + s))\n"
                    ),
                    "stdout_stderr_log": "All 8 unit assertions passed.",
                    "exit_code": 0,
                    "score": 1.0,
                },
            ],
        },
        {
            "task_id": "ot2_serial_dilution_03",
            "source_dataset": "opentrons_stepbot_repair",
            "source_url": "https://github.com/Opentrons/opentrons",
            "license": "Apache-2.0",
            "purpose_tag": "train",
            "prompt": "Transfer 50 uL buffer from reservoir A1 to plate A1 on OT-2 API v2 with clean tip lifecycle.",
            "attempts": [
                {
                    "attempt_index": 0,
                    "code": (
                        "def run(protocol):\n"
                        "    tips = protocol.load_labware('opentrons_96_tiprack_300ul', '1')\n"
                        "    res = protocol.load_labware('nest_12_reservoir_15ml', '2')\n"
                        "    plate = protocol.load_labware('corning_96_wellplate_360ul_flat', '3')\n"
                        "    p300 = protocol.load_instrument('p300_single_gen2', 'left', tip_racks=[tips])\n"
                        "    p300.aspirate(50, res['A1'])\n"
                        "    p300.dispense(50, plate['A1'])\n"
                    ),
                    "stdout_stderr_log": "opentrons.protocols.api_support.util.TipAttachedError: Cannot perform ASPIRATE without a tip attached.",
                    "exit_code": 1,
                    "verifier_score": 0.0,
                },
                {
                    "attempt_index": 1,
                    "rationale": "Call pick_up_tip() before aspirate() and drop_tip() after dispense().",
                    "code": (
                        "def run(protocol):\n"
                        "    tips = protocol.load_labware('opentrons_96_tiprack_300ul', '1')\n"
                        "    res = protocol.load_labware('nest_12_reservoir_15ml', '2')\n"
                        "    plate = protocol.load_labware('corning_96_wellplate_360ul_flat', '3')\n"
                        "    p300 = protocol.load_instrument('p300_single_gen2', 'left', tip_racks=[tips])\n"
                        "    p300.pick_up_tip()\n"
                        "    p300.aspirate(50, res['A1'])\n"
                        "    p300.dispense(50, plate['A1'])\n"
                        "    p300.drop_tip()\n"
                    ),
                    "stdout_stderr_log": "Simulation succeeded: 4 commands completed with 0 deck anomalies.",
                    "exit_code": 0,
                    "verifier_score": 1.0,
                },
            ],
        },
        {
            "task_id": "ot2_pcr_mastermix_04",
            "source_dataset": "opentrons_stepbot_repair",
            "source_url": "https://github.com/Opentrons/opentrons",
            "license": "Apache-2.0",
            "purpose_tag": "train",
            "prompt": "Dispense 20 uL PCR mastermix into B1 and mix 3x at 15 uL without exceeding 20 uL p20 tip capacity.",
            "attempts": [
                {
                    "attempt_index": 0,
                    "code": (
                        "def run(protocol):\n"
                        "    tips = protocol.load_labware('opentrons_96_tiprack_20ul', '1')\n"
                        "    mm = protocol.load_labware('opentrons_24_tuberack_nest_1.5ml_snapcap', '2')\n"
                        "    pcr = protocol.load_labware('nest_96_wellplate_100ul_pcr_full_skirt', '3')\n"
                        "    p20 = protocol.load_instrument('p20_single_gen2', 'right', tip_racks=[tips])\n"
                        "    p20.pick_up_tip()\n"
                        "    p20.aspirate(35, mm['A1'])\n"
                        "    p20.dispense(35, pcr['B1'])\n"
                        "    p20.drop_tip()\n"
                    ),
                    "stdout_stderr_log": "AssertionError: Cannot aspirate more than pipette max volume (35.0 uL > 20.0 uL).",
                    "exit_code": 1,
                    "verifier_score": 0.0,
                },
                {
                    "attempt_index": 1,
                    "rationale": "Clamp aspirate volume to 20 uL within p20 capacity and mix(3, 15).",
                    "code": (
                        "def run(protocol):\n"
                        "    tips = protocol.load_labware('opentrons_96_tiprack_20ul', '1')\n"
                        "    mm = protocol.load_labware('opentrons_24_tuberack_nest_1.5ml_snapcap', '2')\n"
                        "    pcr = protocol.load_labware('nest_96_wellplate_100ul_pcr_full_skirt', '3')\n"
                        "    p20 = protocol.load_instrument('p20_single_gen2', 'right', tip_racks=[tips])\n"
                        "    p20.pick_up_tip()\n"
                        "    p20.aspirate(20, mm['A1'])\n"
                        "    p20.dispense(20, pcr['B1'])\n"
                        "    p20.mix(3, 15, pcr['B1'])\n"
                        "    p20.drop_tip()\n"
                    ),
                    "stdout_stderr_log": "Simulation succeeded: volumes within p20 bounds.",
                    "exit_code": 0,
                    "verifier_score": 1.0,
                },
            ],
        },
    ]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Pipeline 8: Agent Execution & Protocol-Repair Trace Post-Training Pipeline."
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Input JSONL file of execution traces (defaults to built-in permissive smoke traces).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional directory to write sft_train.jsonl, dpo_train.jsonl, rlvr_*.jsonl, and manifest.json.",
    )
    parser.add_argument(
        "--allow-non-commercial",
        action="store_true",
        help="Explicitly allow non-commercial datasets for academic-only runs.",
    )
    parser.add_argument(
        "--list-sources",
        action="store_true",
        help="Print verified public execution-trace dataset registry as JSON and exit.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.list_sources:
        print(
            json.dumps(
                {k: v.to_dict() for k, v in EXECUTION_TRACE_SOURCES.items()},
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    pipeline = ExecutionLogPostTrainPipeline(
        commercial_only=not args.allow_non_commercial,
        allow_non_commercial=bool(args.allow_non_commercial),
    )
    if args.input:
        records = pipeline.load_jsonl(args.input)
        result = pipeline.run(records, output_dir=args.output_dir)
    else:
        result = pipeline.run(build_reference_execution_traces(), output_dir=args.output_dir)

    print(json.dumps(result["summary"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
