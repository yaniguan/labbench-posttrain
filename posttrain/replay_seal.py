"""Seal an episode record and verify it by deterministic replay.

A sealed record holds four JSON fields: `inputs`, `actions`, `observations`
and `outcome`. A SHA-256 digest over their canonical JSON (sorted keys, no
whitespace, ASCII, no NaN) is stored next to them.

The verifier trusts nothing in the record. It recomputes the digest, then
replays `actions` from `inputs` through a deterministic host checker and
compares the replayed observations and outcome with the recorded ones. A
record that fails any check raises `ReplayMismatch`. `ReplayVerifier`
turns that into reward 0 and counts the rejection.

A checker is `checker(inputs, actions) -> (observations, outcome)`. It must
be a pure function of its arguments. Bind the record to the task the host
selected with `expected_inputs`, otherwise a record could carry its own
easier inputs.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Callable

FORMAT = "labbench.replay_seal.v1"
_KEYS = frozenset({"format", "inputs", "actions", "observations", "outcome", "sha256"})

Checker = Callable[[Any, list], tuple[Any, Any]]


class ReplayMismatch(ValueError):
    """The record is malformed, its digest is wrong, or replay disagrees."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


def canonical_json(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ReplayMismatch("not_canonical_json", str(exc)) from exc


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("ascii")).hexdigest()


def seal_record(inputs: Any, actions: list, observations: Any, outcome: Any) -> dict:
    """Return a JSON-only record with its digest. Tuples become lists."""
    if not isinstance(actions, (list, tuple)):
        raise ReplayMismatch("bad_actions", "actions must be a list")
    body = {
        "format": FORMAT,
        "inputs": inputs,
        "actions": list(actions),
        "observations": observations,
        "outcome": outcome,
    }
    body = json.loads(canonical_json(body))
    return {**body, "sha256": digest(body)}


def replay_episode(inputs: Any, actions: list, checker: Checker) -> dict:
    """Run the checker and seal what it returns."""
    observations, outcome = checker(inputs, list(actions))
    return seal_record(inputs, actions, observations, outcome)


def verify_record(record: Any, checker: Checker, *, expected_inputs: Any = None) -> Any:
    """Return the replayed outcome, or raise `ReplayMismatch`."""
    if not isinstance(record, dict) or set(record) != _KEYS:
        raise ReplayMismatch("malformed", "expected keys " + ",".join(sorted(_KEYS)))
    if record["format"] != FORMAT:
        raise ReplayMismatch("format", str(record["format"]))
    body = {k: v for k, v in record.items() if k != "sha256"}
    if record["sha256"] != digest(body):
        raise ReplayMismatch("digest")
    if expected_inputs is not None and canonical_json(expected_inputs) != canonical_json(record["inputs"]):
        raise ReplayMismatch("inputs", "record inputs differ from the host task")
    if not isinstance(record["actions"], list):
        raise ReplayMismatch("bad_actions", "actions must be a list")
    try:
        replayed = replay_episode(record["inputs"], record["actions"], checker)
    except ReplayMismatch:
        raise
    except Exception as exc:  # a checker that cannot replay the record cannot vouch for it
        raise ReplayMismatch("replay_error", f"{type(exc).__name__}: {exc}") from exc
    if canonical_json(replayed["observations"]) != canonical_json(record["observations"]):
        raise ReplayMismatch("observations", "replayed observations differ")
    if canonical_json(replayed["outcome"]) != canonical_json(record["outcome"]):
        raise ReplayMismatch("outcome", "replayed outcome differs")
    return replayed["outcome"]


class ReplayVerifier:
    """Reward from sealed records only. Rejected records score 0 and are counted."""

    def __init__(self, checker: Checker, *, reward_key: str = "reward") -> None:
        self.checker = checker
        self.reward_key = reward_key
        self.counts: dict[str, Any] = {"verified": 0, "rejected": 0, "reasons": {}}

    def verify(self, record: Any, *, expected_inputs: Any = None) -> tuple[Any, str | None]:
        """(outcome, None) when verified, (None, reason) when rejected."""
        try:
            outcome = verify_record(record, self.checker, expected_inputs=expected_inputs)
        except ReplayMismatch as exc:
            self.counts["rejected"] += 1
            self.counts["reasons"][exc.reason] = self.counts["reasons"].get(exc.reason, 0) + 1
            return None, exc.reason
        self.counts["verified"] += 1
        return outcome, None

    def reward(self, record: Any, *, expected_inputs: Any = None) -> float:
        outcome, _ = self.verify(record, expected_inputs=expected_inputs)
        if outcome is None:
            return 0.0
        value = outcome.get(self.reward_key) if isinstance(outcome, dict) else outcome
        return float(value)
