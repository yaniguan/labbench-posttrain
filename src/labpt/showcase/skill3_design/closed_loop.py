"""Closed-loop evaluation for Skill 3.

Each round the policy sees only the public item (with all observations made
so far), proposes a batch, and receives noisy simulated measurements of its
feasible points from the hidden landscape. The reported metric is the simple
normalized regret ``(f* - max f(x)) / (f* - f_rand)`` of the best point
measured so far, tracked after every round.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from .landscapes import landscape_from_item
from .teacher import public_item
from .verifier import parse_skill3_output, validate_schema

Policy = Callable[[dict[str, Any]], Any]


def run_closed_loop(item: Mapping[str, Any], policy_fn: Policy, n_rounds: int = 4, seed: int = 0) -> dict[str, Any]:
    """Run ``n_rounds`` propose-measure-update rounds and return the regret trajectory."""
    land = landscape_from_item(item)
    hidden = item["hidden"]
    f_star, span = float(hidden["f_star"]), float(hidden["span"])
    state = public_item(item)
    batch_size = int(state["input"]["budget"]["batch_size"])
    rng = np.random.default_rng([int(item.get("seed", 0)) % (2**63), int(seed), 0x51])

    counts: dict[tuple, int] = {}
    best_true = -np.inf
    for o in state["input"]["observations"]:
        key = tuple(round(float(o["x"][n]), 9) for n in land.names)
        counts[key] = counts.get(key, 0) + 1
        best_true = max(best_true, land.evaluate_true(o["x"]))

    def regret(v: float) -> float:
        return float((f_star - v) / span)

    trajectory = [regret(best_true)]
    rounds: list[dict[str, Any]] = []
    for r in range(n_rounds):
        state["input"]["budget"]["rounds_left"] = n_rounds - r
        output = policy_fn(public_item(state))
        obj, err = parse_skill3_output(output)
        if obj is not None:
            err = validate_schema(state, obj)
        batch = obj["next_batch"] if obj is not None and err is None else []
        if len(batch) != batch_size and err is None:
            err = f"next_batch has {len(batch)} points, expected {batch_size}"
            batch = batch[:batch_size]
        n_feasible = 0
        for pt in batch:
            ok, _ = land.point_feasible(pt)
            if not ok:
                continue
            n_feasible += 1
            x = {n: float(pt[n]) for n in land.names}
            key = tuple(round(x[n], 9) for n in land.names)
            y = land.observe_noisy(x, rng)
            state["input"]["observations"].append({"x": x, "y": float(y), "replicate": counts.get(key, 0)})
            counts[key] = counts.get(key, 0) + 1
            best_true = max(best_true, land.evaluate_true(x))
        trajectory.append(regret(best_true))
        rounds.append({"round": r, "n_feasible": n_feasible, "error": err, "regret": trajectory[-1]})

    return {
        "item_id": item.get("id"),
        "regret_trajectory": trajectory,
        "initial_regret": trajectory[0],
        "final_regret": trajectory[-1],
        "rounds": rounds,
        "n_observations": len(state["input"]["observations"]),
    }
