"""Frontier-model adjudication for disagreements and low-confidence pairs.

Calls an external model command line (configured via ALIGN_ADJUDICATOR_CMD or cmd=) with a
strict JSON prompt and caches verdicts on disk by content hash. It is used for
audits and label checks, never inside the default reward path.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence

LABELS = ("entailed", "contradicted", "missing", "hallucinated")
DEFAULT_CMD: tuple[str, ...] = tuple(shlex.split(os.environ.get("ALIGN_ADJUDICATOR_CMD", "")))

PROMPT = """You check whether a structured lab-protocol step faithfully encodes a source protocol step.
Labels:
- entailed: every quantity, target, reagent and operation in the IR step is stated in the source step (after unit conversion), and nothing in the source step that the IR should carry is lost.
- contradicted: the IR step states a different value, unit, target, reagent or operation than the source.
- missing: the IR step leaves out a quantity, target, condition or vague phrase (hole) that the source states.
- hallucinated: the IR step adds a number, target or resource that the source does not state.
If several apply, pick the most severe in this order: contradicted, hallucinated, missing.
Shorthand like overnight, on ice and room temperature may be encoded as a value inside the interval of the versioned defaults table (overnight 12-18 h, on ice 0-4 C, room temperature 20-25 C); that counts as entailed.

SOURCE STEP:
{source}

IR STEP:
{ir}

Reply with JSON only: {{"label": "<one of entailed|contradicted|missing|hallucinated>", "reason": "<short>"}}"""


@dataclass
class Adjudication:
    label: Optional[str]
    reason: str
    cached: bool
    seconds: float
    raw: str = ""
    failure_reason: Optional[str] = None


def _key(source: str, ir: str) -> str:
    return hashlib.sha256((source + "\x1f" + ir).encode()).hexdigest()[:24]


def classify_failure_reason(reason: str) -> str:
    """Normalize a failed adjudication reason into a canonical failure bucket (#101)."""
    r = (reason or "").strip().lower()
    if not r:
        return "unknown"
    if "timeout" in r:
        return "timeout"
    if "filenotfound" in r or "missing_binary" in r or "not found" in r:
        return "missing_binary"
    if "missing_command" in r or "no adjudicator command" in r:
        return "missing_command"
    if "nonzero_exit" in r or "returncode" in r:
        return "nonzero_exit"
    if r in ("no json", "bad json", "invalid label") or "unparsed" in r or "json" in r:
        return "unparsed_output"
    if "oserror" in r or "permission" in r:
        return "os_error"
    return "other"


def parse_verdict(text: str) -> tuple[Optional[str], str]:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None, "no json"
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None, "bad json"
    lab = str(d.get("label", "")).strip().lower()
    if lab not in LABELS:
        return None, "invalid label"
    return lab, str(d.get("reason", ""))[:300]


def adjudicate(
    cases: Iterable[tuple[str, str]],
    *,
    cmd: Sequence[str] = DEFAULT_CMD,
    cache_dir: str | os.PathLike = ".align_cache",
    timeout_s: float = 180.0,
    retries: int = 0,
) -> list[Adjudication]:
    """Adjudicate (source_step_text, rendered_ir_step) pairs with structured failure reporting."""
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    cmd_list = list(cmd)
    out: list[Adjudication] = []
    for source, ir in cases:
        f = cdir / f"{_key(source, ir)}.json"
        if f.exists():
            d = json.loads(f.read_text(encoding="utf-8"))
            out.append(Adjudication(d["label"], d["reason"], True, 0.0, d.get("raw", ""), None))
            continue
        if not cmd_list:
            out.append(Adjudication(None, "missing_command: ALIGN_ADJUDICATOR_CMD is empty", False, 0.0, "", "missing_command"))
            continue

        last_adj: Optional[Adjudication] = None
        for _attempt in range(max(1, int(retries) + 1)):
            t0 = time.time()
            try:
                proc = subprocess.run(
                    cmd_list,
                    input=PROMPT.format(source=source, ir=ir),
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
                raw = proc.stdout or ""
                dt = time.time() - t0
            except subprocess.TimeoutExpired:
                last_adj = Adjudication(None, "error: TimeoutExpired", False, time.time() - t0, "", "timeout")
                continue
            except FileNotFoundError:
                last_adj = Adjudication(None, "error: FileNotFoundError", False, time.time() - t0, "", "missing_binary")
                break
            except OSError as e:
                last_adj = Adjudication(None, f"error: {type(e).__name__}: {e}", False, time.time() - t0, "", "os_error")
                break

            lab, reason = parse_verdict(raw)
            if lab is not None:
                f.write_text(json.dumps({"label": lab, "reason": reason, "raw": raw[-2000:], "seconds": dt}), encoding="utf-8")
                last_adj = Adjudication(lab, reason, False, dt, raw[-2000:], None)
                break
            if proc.returncode != 0 and not raw.strip():
                err_txt = (proc.stderr or "").strip()[:200]
                last_adj = Adjudication(
                    None,
                    f"nonzero_exit({proc.returncode}): {err_txt}",
                    False,
                    dt,
                    raw[-2000:],
                    "nonzero_exit",
                )
            else:
                last_adj = Adjudication(None, reason, False, dt, raw[-2000:], classify_failure_reason(reason))
        assert last_adj is not None
        out.append(last_adj)
    return out
