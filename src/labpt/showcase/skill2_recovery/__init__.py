"""Skill 2: run diagnosis and recovery.

- ``faults``: physical fault models and the fault-aware simulator.
- ``telemetry``: failure point, true-state snapshot, noisy observable trace.
- ``generator``: ``generate_skill2_item(seed, split)`` with a verified oracle recovery.
- ``planner``: model-based recovery planner (oracle on the truth, teacher on its estimate).
- ``teacher``: bounded likelihood search over fault hypotheses from public inputs.
- ``heuristic``: per-channel threshold detector plus "fresh tips, redo failed wells".
- ``verifier``: ``verify_skill2(item, output)`` replays the hidden state and scores the recovery.
"""

from .faults import FAULT_TYPES
from .generator import generate_skill2_item
from .heuristic import heuristic_solve
from .teacher import teacher_solve
from .telemetry import remaining_protocol, replay_to_failure
from .verifier import verify_skill2

__all__ = [
    "FAULT_TYPES",
    "generate_skill2_item",
    "heuristic_solve",
    "remaining_protocol",
    "replay_to_failure",
    "teacher_solve",
    "verify_skill2",
]
