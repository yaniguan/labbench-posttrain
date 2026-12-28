"""LabDojo replay-verified environment for the `labrl` registry.

LabDojo is optional and imported only when an environment is built. See
`posttrain.labdojo_bridge` and docs/LABDOJO_INTEGRATION.md.
"""
from __future__ import annotations

from typing import Any

from labrl.core.types import RewardPacket
from labrl.envs import VerifiableEnv


class LabDojoEnv(VerifiableEnv):
    """`info` is a row from `posttrain.labdojo_bridge.build_grpo_prompts`; the scalar is LabDojo's replay-verified 0/1."""

    name: str = "labdojo"
    multi_reward: bool = True

    def __init__(self, *, tasks: list[str] | None = None, seeds: list[int] | None = None, **kw: Any) -> None:
        from posttrain import labdojo_bridge as lb

        self._lb = lb
        self.tasks = list(lb.shipped_tasks()) if tasks is None else list(tasks)
        self.seeds = [0, 1] if seeds is None else list(seeds)
        self.reward = lb.LabDojoVerifiedReward(strict_prompt=False)

    def prompts(self) -> list[dict[str, Any]]:
        return self._lb.build_grpo_prompts(self.tasks, self.seeds)

    def score_observable(self, info: dict[str, Any], completion: str) -> RewardPacket:
        out = self.reward.score_completion(completion, info)
        return RewardPacket(
            scalar=out.value,
            parsed=bool(out.diagnostics.get("parsed")),
            channels={"reward/strict_pass": out.value, "reward/verified": float(bool(out.diagnostics.get("verified")))},
        )
