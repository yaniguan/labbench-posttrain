"""Skill 1: natural-language goal to verified liquid-handling protocol.

- ``nl_grammar``: deterministic template families (16 in-distribution, 8 held out).
- ``generator``: ``generate_skill1_item(seed, split)``.
- ``oracle``: analytic C1V1 / Henderson-Hasselbalch compiler from the gold intent.
- ``heuristic``: regex/slot parser feeding the same compiler, plus the parse-free upper bound.
- ``verifier``: ``verify_skill1(item, output)`` executes the protocol in ``liquid_sim``.
"""

from .generator import SPLITS, effective_seed, generate_skill1_item
from .heuristic import heuristic_oracle_intent, heuristic_solve, parse_goal
from .oracle import compile_intent, oracle_output
from .verifier import verify_skill1

__all__ = [
    "SPLITS",
    "compile_intent",
    "effective_seed",
    "generate_skill1_item",
    "heuristic_oracle_intent",
    "heuristic_solve",
    "oracle_output",
    "parse_goal",
    "verify_skill1",
]
