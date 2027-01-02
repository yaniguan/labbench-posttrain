"""Token budgets and strict JSON extraction shared by every showcase arm.

Every arm of a skill decodes with the same budget, ``ceil(1.3 * p99)`` of the
oracle output lengths, so no arm wins by being allowed longer outputs. The
strict extractor accepts exactly one JSON object or array, optionally inside a
single fenced ``json`` block, and rejects anything else.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from typing import Any

import numpy as np

_BUDGET_EPS = 1e-9


def compute_token_budget(
    token_lengths: Sequence[int],
    multiplier: float = 1.3,
    min_tokens: int = 256,
    max_tokens: int = 2048,
) -> int:
    """Return ``ceil(multiplier * p99(token_lengths))`` clamped to ``[min_tokens, max_tokens]``.

    The percentile uses linear interpolation (the numpy default). A small
    epsilon is subtracted before ``ceil`` so that float noise such as
    ``1.3 * 100 = 130.00000000000003`` does not add a spurious token.
    """
    if len(token_lengths) == 0:
        raise ValueError("token_lengths must be non-empty")
    if not math.isfinite(multiplier) or multiplier <= 0.0:
        raise ValueError(f"multiplier must be positive and finite, got {multiplier!r}")
    if min_tokens < 1 or max_tokens < min_tokens:
        raise ValueError(f"need 1 <= min_tokens <= max_tokens, got {min_tokens}, {max_tokens}")
    arr = np.asarray(token_lengths, dtype=np.float64)
    if np.any(arr < 0) or not np.all(np.isfinite(arr)):
        raise ValueError("token lengths must be finite and non-negative")
    p99 = float(np.percentile(arr, 99.0))
    budget = math.ceil(multiplier * p99 - _BUDGET_EPS)
    return int(min(max(budget, min_tokens), max_tokens))


_TOKEN_PIECE_RE = re.compile(r"[A-Za-z]+|\d|[^\sA-Za-z\d]")
_CHARS_PER_WORD_TOKEN = 4


def approx_token_count(text: str, tokenizer: Any | None = None) -> int:
    """Count tokens with ``tokenizer`` when given, else a deterministic approximation.

    The approximation charges one token per digit and per punctuation
    character, and ``ceil(len / 4)`` tokens per alphabetic run, which tracks
    BPE tokenizers on JSON protocols to within roughly 15%.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if tokenizer is not None:
        try:
            ids = tokenizer.encode(text, add_special_tokens=False)
        except TypeError:
            ids = tokenizer.encode(text)
        return len(ids)
    count = 0
    for piece in _TOKEN_PIECE_RE.findall(text):
        if piece.isalpha():
            count += -(-len(piece) // _CHARS_PER_WORD_TOKEN)
        else:
            count += 1
    return count


def load_tokenizer(name_or_path: str) -> Any | None:
    """Load a Hugging Face tokenizer, or return ``None`` if transformers is unavailable."""
    try:
        from transformers import AutoTokenizer
    except ImportError:
        return None
    return AutoTokenizer.from_pretrained(name_or_path)


_FENCE_RE = re.compile(r"\A```(?:json)?[ \t]*\n(?P<body>.*?)\n?[ \t]*```\Z", re.DOTALL)


class _StrictJSONError(ValueError):
    pass


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise _StrictJSONError(f"duplicate key {key!r}")
        out[key] = val
    return out


def _reject_constant(name: str) -> Any:
    raise _StrictJSONError(f"non-finite constant {name} is not allowed")


_DECODER = json.JSONDecoder(object_pairs_hook=_reject_duplicates, parse_constant=_reject_constant)


def json_extract_strict(text: str) -> tuple[dict | list | None, str | None]:
    """Extract exactly one JSON object or array from ``text``.

    Accepted forms are a bare JSON value, or that value inside one fenced
    block opened by three backticks with an optional ``json`` tag. Leading or
    trailing prose, a second JSON value, extra fences, duplicate keys,
    ``NaN``/``Infinity``, and top-level scalars are all rejected.

    Returns ``(value, None)`` on success and ``(None, error_message)`` otherwise.
    """
    if not isinstance(text, str):
        return None, "input is not a string"
    body = text.strip()
    if not body:
        return None, "empty output"
    if body.startswith("```"):
        m = _FENCE_RE.match(body)
        if m is None:
            return None, "malformed or extra content around the code fence"
        body = m.group("body").strip()
        if "```" in body:
            return None, "multiple code fences"
    if not body or body[0] not in "{[":
        return None, "output must start with a JSON object or array"
    try:
        value, end = _DECODER.raw_decode(body)
    except _StrictJSONError as exc:
        return None, str(exc)
    except json.JSONDecodeError as exc:
        return None, f"invalid JSON: {exc.msg}"
    if body[end:].strip():
        return None, "trailing content after the JSON value"
    if not isinstance(value, (dict, list)):
        return None, "top-level JSON value must be an object or array"
    return value, None
