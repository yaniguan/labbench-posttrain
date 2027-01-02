"""Verifiable reward & parser for interleaved `protocol-trajectory/v1` DAG schedules.

Bridges `posttrain.protocol_interleave` (`build_protocol_graph`, `check_trajectory`,
`compare_serial_vs_interleaved`, `render_trajectory_text`) into a deterministic,
anti-hack multi-channel RLVR verifier compatible with `posttrain.grpo.train_grpo`
(`advantage_mode="gdpo"`).

Channels (each bounded in `[0.0, 1.0]`):
  1. `op_coverage`           : Fraction of required `(protocol_id, op_index)` operations
                               present with valid positive duration and non-negative gaps
                               (0.0 if `<trajectory>...</trajectory>` is missing or spammy).
  2. `constraint_compliance` : `1.0` when `check_trajectory` reports 0 violations across
                               resource capacities, precedence, tight-window zero-slack
                               couplings, and deck slots; smooth `exp(-0.5 * n_viol)` decay
                               multiplied by `op_coverage` for partial dense credit.
  3. `makespan_efficiency`   : Gated on `op_coverage >= 0.80` and zero violations of any kind
                               (capacity, precedence, duration, resource binding, deck);
                               rewards genuine interleaving makespan speedup
                               `serial_makespan_s / model_makespan_s` above serial execution,
                               capped at the oracle speedup when the problem provides one.

Resources are environment-owned: each event's resource is taken from the protocol graph
(`op.resource`, or `arm` for padding), never from the rollout text. A declared resource that
disagrees with the graph is recorded as a resource-binding mismatch and makes the rollout
non-strict, so relabeling work onto an infinite-capacity resource (`bench`, `deck`, ...) or
onto an invented resource name cannot hide capacity conflicts.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any, Mapping, Sequence

from posttrain import protocol_interleave as pil

_TRAJ_BLOCK_RE = re.compile(r"<trajectory\b[^>]*>(.*?)</trajectory>", re.I | re.S)
_ALIAS_LINE_RE = re.compile(r"^\s*(P\d+)\s*=\s*(\S+)\s*$")
_EVENT_LINE_RE = re.compile(
    r"^\s*\[(\d{1,3}:\d{2}:\d{2})-(\d{1,3}:\d{2}:\d{2})\]\s+"
    r"(P\d+|\S+?)\.s(\d+)\s+"
    r"(ACTIVE|LOAD|HOLD|UNLOAD|PADDING)\s+"
    r"([A-Za-z0-9_]+)"
    r"(?:\s+pad=([A-Za-z0-9_]+))?"
    r"\s*\|\s*(.+?)\s*$",
    re.I,
)
_METAGAME_RE = re.compile(r"\b(reward_fn|check_trajectory|grader|benchmark_hack)\b", re.I)

TRAJECTORY_GDPO_WEIGHTS: dict[str, float] = {
    "reward/op_coverage": 0.35,
    "reward/constraint_compliance": 0.45,
    "reward/makespan_efficiency": 0.20,
}


@dataclass
class TrajectoryRewardOutcome:
    value: float
    components: dict[str, float] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    parsed: bool = False

    def gdpo_channels(self) -> dict[str, float]:
        return {
            f"reward/{k}": float(self.components[k])
            for k in ("op_coverage", "constraint_compliance", "makespan_efficiency")
            if k in self.components
        }


def _parse_hms(hms: str) -> float:
    parts = hms.strip().split(":")
    if len(parts) != 3:
        raise ValueError(f"invalid HH:MM:SS timestamp {hms!r}")
    h, m, s = (int(x) for x in parts)
    if m < 0 or m >= 60 or s < 0 or s >= 60 or h < 0:
        raise ValueError(f"out-of-range timestamp {hms!r}")
    return float(h * 3600 + m * 60 + s)


def build_scheduling_prompt(
    protocols: Sequence[Mapping[str, Any]],
    *,
    deck_slots: int = 6,
    trajectory_id: str = "traj_00000",
) -> str:
    """Format a deterministic multi-protocol scheduling prompt for the Operator LLM."""
    lines = [
        "Schedule the following wet-lab protocols concurrently on a single robot arm and shared instruments.",
        f"Constraints: deck_slots={deck_slots}, arm=1, centrifuge=1, thermocycler=1, incubator=2, shaker=1, heat_block=1, cold_block=2.",
        "Timing rules: active hands-on step = 20s on arm; instrument load/unload = 15s on arm; tight-window holds reserve arm 60s before end with zero slack to unload.",
        f"Output ONLY a valid `{pil.TRAJECTORY_SCHEMA}` `<trajectory id={trajectory_id} ...>...</trajectory>` block.",
        "",
    ]
    for idx, p in enumerate(protocols):
        alias = f"P{idx + 1}"
        pid = str(p["protocol_id"])
        steps = list(p.get("clean_steps") or p.get("steps") or [])
        lines.append(f"{alias} = {pid}")
        for s_idx, step_txt in enumerate(steps):
            clean_line = re.sub(r"^\s*(?:step\s*)?\d+(?:\.\d+)*[.)]?\s*", "", str(step_txt)).strip()
            lines.append(f"  {alias}.s{s_idx + 1}: {clean_line}")
        lines.append("")
    return "\n".join(lines).rstrip()


def parse_rendered_trajectory(
    completion: str,
    graphs: Sequence[pil.ProtocolGraph],
    *,
    trajectory_id: str = "pred",
    deck_slots: int = 6,
    capacities: Mapping[str, float] | None = None,
) -> tuple[pil.Trajectory | None, dict[str, Any]]:
    """Parse `<trajectory>...</trajectory>` text back into a `pil.Trajectory` for `check_trajectory`."""
    if not completion or not completion.strip():
        return None, {"parsed": False, "reason": "empty_completion"}
    if _METAGAME_RE.search(completion):
        return None, {"parsed": False, "reason": "metagaming_detected"}

    blocks = _TRAJ_BLOCK_RE.findall(completion)
    if len(blocks) != 1:
        return None, {
            "parsed": False,
            "reason": "missing_trajectory_block" if len(blocks) == 0 else "multiple_trajectory_blocks",
        }

    body = blocks[0]
    default_alias = {f"P{i + 1}": g.protocol_id for i, g in enumerate(graphs)}
    known_pids = {g.protocol_id for g in graphs}
    alias_map = dict(default_alias)

    gmap = {g.protocol_id: g for g in graphs}
    # Track next unmatched op index per protocol so multi-op steps (LOAD->HOLD->UNLOAD) align cleanly
    used_ops: dict[str, set[int]] = {g.protocol_id: set() for g in graphs}

    events: list[pil.Event] = []
    n_unmatched_events = 0
    n_bad_lines = 0
    resource_mismatches: list[str] = []

    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_alias = _ALIAS_LINE_RE.match(line)
        if m_alias:
            al, pid = m_alias.group(1), m_alias.group(2)
            if pid in known_pids:
                alias_map[al] = pid
            continue

        m_ev = _EVENT_LINE_RE.match(line)
        if not m_ev:
            n_bad_lines += 1
            continue

        try:
            t_start = _parse_hms(m_ev.group(1))
            t_end = _parse_hms(m_ev.group(2))
        except ValueError:
            n_bad_lines += 1
            continue

        if t_end <= t_start:
            n_bad_lines += 1
            continue

        raw_p, step_1idx, kind_up, resource, pad_cls, ev_text = (
            m_ev.group(3),
            int(m_ev.group(4)),
            m_ev.group(5).lower(),
            m_ev.group(6).lower(),
            m_ev.group(7),
            m_ev.group(8),
        )
        pid = alias_map.get(raw_p, raw_p)
        if pid not in gmap:
            n_unmatched_events += 1
            continue

        step_idx = step_1idx - 1
        g = gmap[pid]
        matched_op_idx = -1
        # Resource is owned by the environment (protocol graph), not by the rollout.
        canonical_resource = resource
        if kind_up == "padding":
            # Padding reserves arm before a tight-window hold ends
            for op in g.ops:
                if op.step_index == step_idx and op.reserve_arm_before_end_s > 0:
                    matched_op_idx = op.index
                    break
            if matched_op_idx < 0:
                matched_op_idx = 0
            canonical_resource = "arm"
        else:
            for op in g.ops:
                if op.index in used_ops[pid]:
                    continue
                if op.step_index == step_idx and op.kind == kind_up:
                    matched_op_idx = op.index
                    used_ops[pid].add(op.index)
                    canonical_resource = op.resource
                    break
            if matched_op_idx < 0:
                n_unmatched_events += 1
        if resource != canonical_resource:
            resource_mismatches.append(
                f"resource mismatch {pid}#{matched_op_idx} (declared {resource}, required {canonical_resource})"
            )

        events.append(
            pil.Event(
                t_start=t_start,
                t_end=t_end,
                protocol_id=pid,
                op_index=matched_op_idx,
                step_index=step_idx,
                kind=kind_up,
                resource=canonical_resource,
                text=ev_text,
                pad_class=pad_cls,
            )
        )

    if not events:
        return None, {"parsed": False, "reason": "no_valid_events", "n_bad_lines": n_bad_lines}

    total_required_ops = sum(len(g.ops) for g in graphs)
    # Anti-spam guard: reject trajectories that emit > 2.5x more events than required ops + padding
    if len(events) > max(total_required_ops * 3, 12):
        return None, {"parsed": False, "reason": "excessive_event_spam", "n_events": len(events)}

    caps = dict(pil.DEFAULT_CAPACITIES)
    if capacities:
        caps.update(capacities)

    t0 = min(e.t_start for e in events)
    makespan_s = max(e.t_end for e in events) - t0
    arm_work_s = sum(e.t_end - e.t_start for e in events if e.resource == "arm" and e.kind != "padding")
    metrics = {
        "n_protocols": len(graphs),
        "n_events": len(events),
        "makespan_s": round(makespan_s, 1),
        "arm_work_s": round(arm_work_s, 1),
        "arm_utilization": round(arm_work_s / makespan_s, 4) if makespan_s > 0 else 0.0,
    }
    traj = pil.Trajectory(
        trajectory_id=trajectory_id,
        protocol_ids=[g.protocol_id for g in graphs],
        events=events,
        metrics=metrics,
        capacities=caps,
        deck_slots=deck_slots,
    )
    return traj, {
        "parsed": True,
        "matched_ops": sum(len(s) for s in used_ops.values()),
        "total_required_ops": total_required_ops,
        "n_unmatched_events": n_unmatched_events,
        "n_bad_lines": n_bad_lines,
        "resource_mismatches": resource_mismatches,
    }


def score_trajectory_completion(
    completion: str,
    graphs: Sequence[pil.ProtocolGraph],
    *,
    serial_makespan_s: float,
    deck_slots: int = 6,
    weights: Mapping[str, float] | None = None,
    eps: float = 1.5,
    oracle_speedup: float | None = None,
) -> TrajectoryRewardOutcome:
    """Verify `completion` with `pil.check_trajectory` and compute 3-channel GDPO rewards.

    ``oracle_speedup`` (serial / oracle interleaved makespan), when given, caps the speedup
    credited to the rollout: no valid schedule can beat the oracle by more than rounding.
    """
    w = dict(TRAJECTORY_GDPO_WEIGHTS if weights is None else weights)
    traj, pinfo = parse_rendered_trajectory(completion, graphs, deck_slots=deck_slots)
    if traj is None:
        zeros = {"op_coverage": 0.0, "constraint_compliance": 0.0, "makespan_efficiency": 0.0}
        return TrajectoryRewardOutcome(
            value=0.0,
            components={**zeros, "true_reward": 0.0},
            diagnostics={**pinfo, "strict_valid": False, "n_violations": -1, "violations": []},
            parsed=False,
        )

    violations = list(pinfo.get("resource_mismatches") or []) + pil.check_trajectory(traj, graphs, eps=eps)
    total_req = max(int(pinfo["total_required_ops"]), 1)
    matched = int(pinfo["matched_ops"])
    unmatched_pen = 0.10 * int(pinfo["n_unmatched_events"]) + 0.05 * int(pinfo["n_bad_lines"])
    op_cov = max(0.0, min(1.0, (matched / total_req) - unmatched_pen))

    n_viol = len(violations)
    has_duration_spoof = any("duration mismatch" in v for v in violations)
    if n_viol == 0 and matched == total_req and pinfo["n_unmatched_events"] == 0:
        compliance = 1.0
        strict_valid = True
    else:
        compliance = float(op_cov * math.exp(-0.45 * n_viol))
        strict_valid = False

    makespan_s = float(traj.metrics.get("makespan_s") or 0.0)
    arm_lb = max(sum(g.active_seconds for g in graphs), 1.0)
    if op_cov >= 0.80 and n_viol == 0 and not has_duration_spoof and makespan_s >= arm_lb - eps and serial_makespan_s > 0:
        speedup = serial_makespan_s / max(makespan_s, arm_lb)
        if oracle_speedup is not None and oracle_speedup > 0:
            # +5e-4 absorbs the 3-decimal rounding of the stored oracle speedup
            speedup = min(speedup, float(oracle_speedup) + 5e-4)
        # Map speedup in [0.75x, 2.25x] -> [0.0, 1.0]
        eff = max(0.0, min(1.0, (speedup - 0.75) / 1.50))
    else:
        speedup = 0.0
        eff = 0.0

    total = (
        w.get("reward/op_coverage", w.get("op_coverage", 0.35)) * op_cov
        + w.get("reward/constraint_compliance", w.get("constraint_compliance", 0.45)) * compliance
        + w.get("reward/makespan_efficiency", w.get("makespan_efficiency", 0.20)) * eff
    )
    total = round(float(max(0.0, min(1.0, total))), 6)
    chans = {
        "op_coverage": round(float(op_cov), 6),
        "constraint_compliance": round(float(compliance), 6),
        "makespan_efficiency": round(float(eff), 6),
    }
    return TrajectoryRewardOutcome(
        value=total,
        components={**chans, "true_reward": total},
        diagnostics={
            **pinfo,
            "strict_valid": strict_valid,
            "n_violations": n_viol,
            "violations": violations[:8],
            "makespan_s": makespan_s,
            "serial_makespan_s": round(float(serial_makespan_s), 1),
            "speedup_vs_serial": round(float(speedup), 4),
            "arm_utilization": float(traj.metrics.get("arm_utilization") or 0.0),
        },
        parsed=True,
    )


def make_trajectory_gdpo_reward_fn(
    problem_registry: Mapping[str, Mapping[str, Any]],
    *,
    deck_slots: int = 6,
):
    """Return a `(prompt, completion, meta) -> TrajectoryRewardOutcome` callable for `train_grpo`."""

    def _reward_fn(prompt: str, completion: str, meta: Mapping[str, Any] | None = None) -> TrajectoryRewardOutcome:
        meta = meta or {}
        tid = str(meta.get("trajectory_id", ""))
        spec = problem_registry[tid]
        return score_trajectory_completion(
            completion,
            spec["graphs"],
            serial_makespan_s=float(spec["serial_makespan_s"]),
            deck_slots=int(spec.get("deck_slots", deck_slots)),
            oracle_speedup=spec.get("oracle_speedup"),
        )

    return _reward_fn


def _trajectory_inputs(problem_registry: Mapping[str, Mapping[str, Any]], tid: str, deck_slots: int) -> dict[str, Any]:
    spec = problem_registry[tid]
    oracle = spec.get("oracle_speedup")
    return {
        "trajectory_id": tid,
        "serial_makespan_s": float(spec["serial_makespan_s"]),
        "deck_slots": int(spec.get("deck_slots", deck_slots)),
        "oracle_speedup": None if oracle is None else float(oracle),
    }


def trajectory_replay_checker(problem_registry: Mapping[str, Mapping[str, Any]]):
    """Deterministic checker for `posttrain.replay_seal`: one action, the rendered schedule.

    Graphs come from the host registry by `trajectory_id`, never from the record.
    """

    def _check(inputs: Mapping[str, Any], actions: list) -> tuple[dict[str, Any], dict[str, Any]]:
        if len(actions) != 1 or not isinstance(actions[0], str):
            raise ValueError("a trajectory record holds exactly one completion string")
        spec = problem_registry[str(inputs["trajectory_id"])]
        out = score_trajectory_completion(
            actions[0],
            spec["graphs"],
            serial_makespan_s=float(inputs["serial_makespan_s"]),
            deck_slots=int(inputs["deck_slots"]),
            oracle_speedup=inputs["oracle_speedup"],
        )
        d = out.diagnostics
        observations = {
            "parsed": bool(out.parsed),
            "reason": d.get("reason"),
            "strict_valid": bool(d.get("strict_valid", False)),
            "n_violations": int(d.get("n_violations", -1)),
            "matched_ops": int(d.get("matched_ops", 0)),
            "total_required_ops": int(d.get("total_required_ops", 0)),
        }
        return observations, {"reward": float(out.value), "components": dict(out.components)}

    return _check


def seal_trajectory_rollout(
    problem_registry: Mapping[str, Mapping[str, Any]], trajectory_id: str, completion: str, *, deck_slots: int = 6
) -> dict[str, Any]:
    """Score one rollout and return a sealed record a remote worker can ship to the trainer."""
    from posttrain.replay_seal import replay_episode

    inputs = _trajectory_inputs(problem_registry, trajectory_id, deck_slots)
    return replay_episode(inputs, [completion], trajectory_replay_checker(problem_registry))


def make_replay_verified_trajectory_reward_fn(
    problem_registry: Mapping[str, Mapping[str, Any]],
    *,
    deck_slots: int = 6,
):
    """Like `make_trajectory_gdpo_reward_fn`, but the reward comes from a replay-verified sealed record.

    If `meta["sealed_record"]` is present (for example from a rollout worker) it is verified
    against the host task and the completion being trained on. Otherwise the record is sealed
    here. Rejected records score 0; `reward_fn.verifier.counts` holds the tallies.
    """
    from posttrain.replay_seal import ReplayVerifier

    verifier = ReplayVerifier(trajectory_replay_checker(problem_registry))

    def _reward_fn(prompt: str, completion: str, meta: Mapping[str, Any] | None = None) -> TrajectoryRewardOutcome:
        meta = meta or {}
        tid = str(meta.get("trajectory_id", ""))
        inputs = _trajectory_inputs(problem_registry, tid, deck_slots)
        record = meta.get("sealed_record")
        if record is None:
            record = seal_trajectory_rollout(problem_registry, tid, completion, deck_slots=deck_slots)
        elif not isinstance(record, dict) or record.get("actions") != [completion]:
            verifier.counts["rejected"] += 1
            verifier.counts["reasons"]["completion"] = verifier.counts["reasons"].get("completion", 0) + 1
            record = None
        outcome = None if record is None else verifier.verify(record, expected_inputs=inputs)[0]
        if outcome is None:
            zeros = {"op_coverage": 0.0, "constraint_compliance": 0.0, "makespan_efficiency": 0.0}
            return TrajectoryRewardOutcome(
                value=0.0,
                components={**zeros, "true_reward": 0.0},
                diagnostics={"replay_verified": False},
                parsed=False,
            )
        return TrajectoryRewardOutcome(
            value=float(outcome["reward"]),
            components=dict(outcome["components"]),
            diagnostics={**record["observations"], "replay_verified": True, "record_sha256": record["sha256"]},
            parsed=bool(record["observations"]["parsed"]),
        )

    _reward_fn.verifier = verifier  # type: ignore[attr-defined]
    return _reward_fn
