"""Unified scoring entry points and environment adapters for the showcase skills.

- :func:`verify_item` dispatches to the skill verifier named by
  ``item["skill"]`` (``protocol``, ``recovery``, ``design``). Verifier modules
  are imported lazily, so each skill works without the others installed.
- :func:`format_only_reward` is the reward of the ``grpo_format`` control arm:
  it checks parseability and schema shape only, never the outcome.
- :class:`ShowcaseEnv` wraps either reward for a training loop and exposes
  the component channels used for per-component (GDPO) advantages.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from typing import Any

from .common.budget import json_extract_strict

SKILLS = ("protocol", "recovery", "design")

_VERIFIERS: Mapping[str, tuple[str, tuple[str, ...]]] = {
    "protocol": ("labpt.showcase.skill1_protocol.verifier", ("verify_skill1", "verify_protocol", "verify")),
    "recovery": ("labpt.showcase.skill2_recovery.verifier", ("verify_skill2", "verify_recovery", "verify")),
    "design": ("labpt.showcase.skill3_design.verifier", ("verify_skill3",)),
}

# Top-level schema per skill for the format-only reward: required key -> type, plus optional keys.
FORMAT_SCHEMAS: Mapping[str, tuple[Mapping[str, type], Mapping[str, type]]] = {
    "protocol": ({"actions": list}, {}),
    "recovery": ({"diagnosis": list, "affected_wells": list, "recovery": list}, {}),
    "design": ({"analysis": dict, "next_batch": list}, {"rationale": str}),
}

_CACHE: dict[str, Callable[[Mapping[str, Any], Any], Any]] = {}


def _skill(item: Mapping[str, Any]) -> str:
    skill = item.get("skill")
    if skill not in SKILLS:
        raise ValueError(f"unknown skill {skill!r}; expected one of {SKILLS}")
    return str(skill)


def get_verifier(skill: str) -> Callable[[Mapping[str, Any], Any], Any]:
    """Import and return the verifier function of ``skill``."""
    if skill in _CACHE:
        return _CACHE[skill]
    if skill not in _VERIFIERS:
        raise ValueError(f"unknown skill {skill!r}")
    module_name, candidates = _VERIFIERS[skill]
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise ImportError(f"verifier for skill {skill!r} is unavailable ({module_name}): {exc}") from exc
    for name in candidates:
        fn = getattr(module, name, None)
        if callable(fn):
            _CACHE[skill] = fn
            return fn
    raise ImportError(f"{module_name} defines none of {candidates}")


def _normalize(result: Any) -> dict[str, Any]:
    """Coerce a verifier result (dict or object with attributes) to the common breakdown shape."""
    if not isinstance(result, Mapping):
        result = {k: getattr(result, k) for k in ("total", "strict_pass", "parsed", "components", "error", "info") if hasattr(result, k)}
    out = dict(result)
    out["total"] = float(out.get("total", 0.0))
    out["strict_pass"] = bool(out.get("strict_pass", False))
    out["parsed"] = bool(out.get("parsed", False))
    out["components"] = {k: float(v) for k, v in dict(out.get("components") or {}).items()}
    out.setdefault("error", None)
    return out


def verify_item(item: Mapping[str, Any], output_text: Any) -> dict[str, Any]:
    """Score ``output_text`` for ``item`` with the verifier of the item's skill."""
    skill = _skill(item)
    out = _normalize(get_verifier(skill)(item, output_text))
    out["skill"] = skill
    return out


def format_only_reward(item: Mapping[str, Any], output_text: Any) -> dict[str, Any]:
    """Graded format reward: 0.3 parse + 0.3 exact top-level keys + 0.4 value types.

    The score never looks at the outcome, so it is the control that a
    true-reward GRPO arm must beat.
    """
    skill = _skill(item)
    required, optional = FORMAT_SCHEMAS[skill]
    comps = {"parse": 0.0, "keys": 0.0, "types": 0.0}
    obj: Any
    err: str | None
    if isinstance(output_text, Mapping):
        obj, err = dict(output_text), None
    else:
        obj, err = json_extract_strict(output_text)
    if obj is None or not isinstance(obj, dict):
        return {"total": 0.0, "strict_pass": False, "parsed": False, "components": comps, "error": err or "not an object", "skill": skill}
    comps["parse"] = 1.0
    keys = set(obj)
    if set(required) <= keys and keys <= set(required) | set(optional):
        comps["keys"] = 1.0
    typed = [isinstance(obj.get(k), t) for k, t in required.items()]
    typed += [isinstance(obj[k], t) for k, t in optional.items() if k in obj]
    comps["types"] = sum(typed) / len(typed)
    if skill == "design" and isinstance(obj.get("next_batch"), list):
        batch_size = int(item["input"]["budget"]["batch_size"])
        if len(obj["next_batch"]) != batch_size:
            comps["types"] *= 0.5
    total = 0.3 * comps["parse"] + 0.3 * comps["keys"] + 0.4 * comps["types"]
    return {"total": float(total), "strict_pass": total >= 1.0 - 1e-12, "parsed": True, "components": comps, "error": None, "skill": skill}


class ShowcaseEnv:
    """Training-loop adapter: ``score(item, text)`` returns reward, strict flag, and component channels."""

    def __init__(self, skill: str, reward: str = "true") -> None:
        if skill not in SKILLS:
            raise ValueError(f"unknown skill {skill!r}")
        if reward not in ("true", "format"):
            raise ValueError("reward must be 'true' or 'format'")
        self.skill = skill
        self.reward = reward
        self.name = f"showcase_{skill}" + ("_format" if reward == "format" else "")

    def score(self, item: Mapping[str, Any], output_text: Any) -> dict[str, Any]:
        if _skill(item) != self.skill:
            raise ValueError(f"{self.name} cannot score a {item.get('skill')!r} item")
        res = verify_item(item, output_text) if self.reward == "true" else format_only_reward(item, output_text)
        res["reward"] = res["total"]
        res["gdpo_channels"] = {f"reward/{k}": v for k, v in res["components"].items()}
        return res

    def __call__(self, item: Mapping[str, Any], output_text: Any) -> float:
        return self.score(item, output_text)["reward"]


ENV_REGISTRY: dict[str, Callable[[], ShowcaseEnv]] = {
    f"showcase_{s}" + suffix: (lambda s=s, r=r: ShowcaseEnv(s, r))
    for s in SKILLS
    for suffix, r in (("", "true"), ("_format", "format"))
}


def make_env(name: str) -> ShowcaseEnv:
    """Build a registered environment, e.g. ``showcase_design`` or ``showcase_design_format``."""
    try:
        return ENV_REGISTRY[name]()
    except KeyError as exc:
        raise ValueError(f"unknown environment {name!r}; known: {sorted(ENV_REGISTRY)}") from exc
