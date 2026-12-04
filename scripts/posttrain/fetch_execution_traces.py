#!/usr/bin/env python3
"""Fetch or materialize verified permissive execution-repair traces into gitignored storage.

Supports:
  - `science_agent_bench` (`osu-nlp-group/ScienceAgentBench`, `MIT`)
  - `hal_harness` (`princeton-pli/hal-harness`, `MIT`)
  - `opentrons_stepbot_repair` (`Opentrons/opentrons`, `Apache-2.0`)

Writes normalized JSONL + SHA-256 provenance manifest to gitignored
`data/open_science_2026/execution_traces/` (never into tracked git paths) and
runs `ExecutionTraceGate` fail-closed before saving.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import urllib.request
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from posttrain.execution_log_pipeline import (  # noqa: E402
    EXECUTION_TRACE_SOURCES,
    ExecutionLogPostTrainPipeline,
    ExecutionTraceGate,
    build_reference_execution_traces,
    normalize_execution_trace,
)

DEFAULT_OUT_DIR = REPO_ROOT / "data" / "open_science_2026" / "execution_traces"

SCIENCE_AGENT_BENCH_META_URL = (
    "https://huggingface.co/api/datasets/osunlp/ScienceAgentBench"
)


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def fetch_upstream_metadata(timeout_s: float = 10.0) -> dict[str, Any]:
    """Query Hugging Face dataset metadata for ScienceAgentBench when network is available."""
    req = urllib.request.Request(
        SCIENCE_AGENT_BENCH_META_URL,
        headers={"User-Agent": "labbench-posttrain-execution-trace-fetcher/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read()
    info = json.loads(raw.decode("utf-8"))
    return {
        "id": info.get("id", "osunlp/ScienceAgentBench"),
        "sha": info.get("sha", ""),
        "card_license": (info.get("cardData") or {}).get("license", "mit"),
        "metadata_sha256": sha256_bytes(raw),
    }


def materialize_traces(
    output_dir: Path,
    *,
    input_jsonl: Path | None = None,
    probe_remote: bool = False,
    allow_non_commercial: bool = False,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    gate = ExecutionTraceGate(
        commercial_only=not allow_non_commercial,
        allow_non_commercial=allow_non_commercial,
    )

    if input_jsonl is not None:
        raw_rows = [
            json.loads(line)
            for line in input_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        raw_rows = build_reference_execution_traces()

    normalized = []
    for idx, row in enumerate(raw_rows):
        rec = normalize_execution_trace(row, index=idx)
        gate.validate_for_training(rec)
        normalized.append(rec)

    traces_path = output_dir / "execution_traces.jsonl"
    lines = [json.dumps(r.to_dict(), ensure_ascii=True, sort_keys=True) for r in normalized]
    traces_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    pipeline = ExecutionLogPostTrainPipeline(
        commercial_only=not allow_non_commercial,
        allow_non_commercial=allow_non_commercial,
    )
    export_summary = pipeline.run(normalized, output_dir=output_dir / "posttrain_views")["summary"]

    remote_meta: dict[str, Any] | None = None
    if probe_remote:
        try:
            remote_meta = fetch_upstream_metadata()
        except Exception as exc:  # pragma: no cover - network optional in offline CI
            remote_meta = {"probe_error": str(exc)}

    manifest = {
        "sources": {k: v.to_dict() for k, v in EXECUTION_TRACE_SOURCES.items()},
        "record_count": len(normalized),
        "traces_file": str(traces_path.name),
        "traces_sha256": sha256_file(traces_path),
        "commercial_only": not allow_non_commercial,
        "posttrain_summary": export_summary,
        "remote_probe": remote_meta,
    }
    manifest_path = output_dir / "sha256_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch and verify permissive agent execution & simulator-repair traces."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Target gitignored directory (default: data/open_science_2026/execution_traces).",
    )
    parser.add_argument(
        "--input-jsonl",
        type=Path,
        default=None,
        help="Optional local raw trace JSONL to normalize, gate, and export.",
    )
    parser.add_argument(
        "--probe-remote",
        action="store_true",
        help="Probe live Hugging Face dataset metadata for ScienceAgentBench.",
    )
    parser.add_argument(
        "--allow-non-commercial",
        action="store_true",
        help="Allow non-commercial licenses for academic-only experiments.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    manifest = materialize_traces(
        args.output_dir,
        input_jsonl=args.input_jsonl,
        probe_remote=bool(args.probe_remote),
        allow_non_commercial=bool(args.allow_non_commercial),
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
