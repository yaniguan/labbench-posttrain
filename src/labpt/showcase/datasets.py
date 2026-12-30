"""Dataset rows, JSONL I/O, and the public-prompt check for the showcase skills.

A dataset row is the generator item plus:

- ``messages``: the zero-shot chat prompt from :func:`prompts.format_prompt`;
- ``sft_target`` / ``reference``: the demonstration target as a dict and as the
  exact completion string the SFT loss is computed on;
- ``reference_source``: ``oracle`` or ``teacher`` (which policy produced it);
- ``prompt_hash``, ``scenario_signature``, ``latent_tuple``: leakage keys.

Split names are canonical (``train_sft``, ``train_grpo``, ``dev``, ``test_id``,
``test_ood``) for every skill. Every row passes :func:`check_public_prompt`
before it is written: no hidden or gold field may reach the prompt.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

from .prompts import PRIVATE_KEYS, format_prompt, parse_task_text, prompt_hash, render_task, task_view

SKILLS = ("protocol", "recovery", "design")
SPLITS = ("train_sft", "train_grpo", "dev", "test_id", "test_ood")
DEFAULT_SIZES = {"train_sft": 6000, "train_grpo": 6000, "dev": 500, "test_id": 1000, "test_ood": 1000}
EVAL_SPLITS = ("dev", "test_id", "test_ood")

# Skill 3 SFT target: the teacher output if it strict-passes or scores at least this much, else the oracle.
TEACHER_MIN_TOTAL = 0.85

# Keys that must never appear anywhere in the policy-visible prompt JSON.
FORBIDDEN_PROMPT_KEYS = frozenset(PRIVATE_KEYS) | frozenset(
    {
        "targets",
        "latent_tuple",
        "scenario_signature",
        "fault_set",
        "faults",
        "theta",
        "x_star",
        "f_star",
        "f_rand",
        "f_rand_batch",
        "info_rand",
        "near_opt",
        "incumbent",
        "info_ref",
        "grid_r_regret",
        "red_herring",
        "tight_limits",
        "template_family",
        "ood_axis",
        "task_family",
        "sft_target",
        "reference",
        "reference_source",
        "recovery_wells",
        "previously_good",
        "oracle_cost",
        "clog_factor",
        "true_factor",
        "k_evap",
        "liquid_frac",
        "onset_step",
        "offset_c",
    }
)


# Duplicate keys that must be disjoint across splits. Skill 3 task text is almost all numbers, so its
# number-normalized prompt hash only identifies the template shape (landscape, factor set, batch size)
# and collides by construction even between frozen eval splits; it is gated on the exact task text.
LEAKAGE_KEYS: dict[str, tuple[str, ...]] = {
    "protocol": ("prompt_hash", "scenario_signature"),
    "recovery": ("prompt_hash", "scenario_signature"),
    "design": ("exact_prompt_hash", "scenario_signature"),
}


def exact_prompt_hash(row: Mapping[str, Any]) -> str:
    """sha256 of the exact task text (no number normalization)."""
    return hashlib.sha256(render_task(row).encode()).hexdigest()


def leakage_key(row: Mapping[str, Any], key: str) -> str:
    return exact_prompt_hash(row) if key == "exact_prompt_hash" else str(row[key])


def _generator(skill: str):
    if skill == "protocol":
        from .skill1_protocol import generate_skill1_item

        return lambda split, i: generate_skill1_item(i, split)
    if skill == "recovery":
        from .skill2_recovery import generate_skill2_item

        return lambda split, i: generate_skill2_item(i, split)
    if skill == "design":
        from .skill3_design import generate_skill3_item, split_seed

        return lambda split, i: generate_skill3_item(split_seed(split, i), split)
    raise ValueError(f"unknown skill {skill!r}")


def _sig3(v: float) -> float:
    if v == 0 or not math.isfinite(v):
        return 0.0
    return float(f"{v:.3g}")


def design_latent_tuple(item: Mapping[str, Any]) -> list[Any]:
    """Skill 3 latent tuple: landscape, factor set, batch size, and hidden constants to 3 significant figures."""
    inp = item["input"]
    theta = item["hidden"]["theta"]
    names = [f["name"] for f in inp["factors"]]
    consts = inp["model"].get("consts", {})
    chem = [str(consts.get(k)) for k in ("indicator", "salt") if k in consts]
    return [
        inp["landscape"],
        len(names),
        *names,
        *chem,
        int(inp["budget"]["batch_size"]),
        len(inp["observations"]),
        *[_sig3(float(theta[k])) for k in sorted(theta)],
    ]


def _signature(skill: str, latent: list[Any]) -> str:
    payload = json.dumps([skill, latent], sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:20]


def choose_sft_target(item: Mapping[str, Any]) -> tuple[dict[str, Any], str, dict[str, Any]]:
    """Return ``(target, source, check)``: oracle for skills 1-2; teacher for skill 3 when it verifies well."""
    from .env import verify_item

    skill = item["skill"]
    if skill == "design" and item.get("teacher_output") is not None:
        check = verify_item(item, item["teacher_output"])
        if check["strict_pass"] or check["total"] >= TEACHER_MIN_TOTAL:
            return dict(item["teacher_output"]), "teacher", check
    check = verify_item(item, item["oracle_output"])
    return dict(item["oracle_output"]), "oracle", check


def completion_text(target: Any) -> str:
    """Exact completion string: compact JSON, the same format as few-shot demonstrations."""
    return json.dumps(target, separators=(",", ":"))


def build_row(skill: str, split: str, index: int) -> dict[str, Any]:
    """Generate item ``index`` of ``split`` for ``skill`` and attach prompt, target, and leakage keys."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    item = dict(_generator(skill)(split, index))
    item["split"] = split
    item["index"] = int(index)
    if skill == "design":
        latent = design_latent_tuple(item)
        item["latent_tuple"] = latent
        item["scenario_signature"] = _signature(skill, latent)
    target, source, check = choose_sft_target(item)
    item["sft_target"] = target
    item["reference"] = completion_text(target)
    item["reference_source"] = source
    item["reference_check"] = {"total": check["total"], "strict_pass": check["strict_pass"]}
    item["messages"] = format_prompt(item)
    item["prompt_hash"] = prompt_hash(item)
    check_public_prompt(item)
    return item


# --------------------------------------------------------------------------- public-prompt check


def _walk_keys(value: Any) -> Iterator[str]:
    if isinstance(value, Mapping):
        for k, v in value.items():
            yield str(k)
            yield from _walk_keys(v)
    elif isinstance(value, list):
        for v in value:
            yield from _walk_keys(v)


def prompt_violations(row: Mapping[str, Any]) -> list[str]:
    """Reasons the row's prompt exposes hidden or gold information (empty list means clean)."""
    problems: list[str] = []
    messages = row.get("messages") or format_prompt(row)
    user_turns = [m["content"] for m in messages if m["role"] == "user"]
    if not user_turns:
        return ["no user turn"]
    task_text = user_turns[-1]
    try:
        task = parse_task_text(str(row.get("skill")), task_text)
    except (ValueError, KeyError, json.JSONDecodeError) as exc:
        return [f"task turn is not parseable: {exc}"]
    if task != json.loads(json.dumps(task_view(row))):
        problems.append("task turn differs from the public task view of the item")
    bad = sorted({k for k in _walk_keys(task) if k in FORBIDDEN_PROMPT_KEYS})
    if bad:
        problems.append(f"forbidden keys in prompt: {bad}")
    for key in ("oracle_output", "teacher_output", "sft_target"):
        val = row.get(key)
        if val is not None and completion_text(val) in task_text:
            problems.append(f"{key} appears verbatim in the prompt")
    if row.get("skill") == "recovery" and "gold" in row:
        gold = row["gold"]
        if completion_text(gold.get("diagnosis", [])) in task_text and gold.get("diagnosis"):
            problems.append("gold diagnosis appears verbatim in the prompt")
    if row.get("skill") == "design" and "hidden" in row:
        x_star = row["hidden"].get("x_star")
        if x_star and json.dumps(x_star, separators=(",", ":")) in task_text:
            problems.append("hidden optimum appears verbatim in the prompt")
    return problems


def check_public_prompt(row: Mapping[str, Any]) -> None:
    problems = prompt_violations(row)
    if problems:
        raise ValueError(f"row {row.get('id')!r} leaks hidden information: {problems}")


# --------------------------------------------------------------------------- I/O


def split_path(data_dir: str | Path, skill: str, split: str) -> Path:
    return Path(data_dir) / skill / f"{split}.jsonl"


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path, limit: int | None = None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            out.append(json.loads(line))
            if limit is not None and len(out) >= limit:
                break
    return out


def load_split(data_dir: str | Path, skill: str, split: str, limit: int | None = None) -> list[dict[str, Any]]:
    return read_jsonl(split_path(data_dir, skill, split), limit)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- latent novelty

LATENT_NOVEL_FILE = "latent_novel.json"
TRAIN_SPLITS = ("train_sft", "train_grpo")


def latent_fingerprint(row: Mapping[str, Any]) -> str:
    """Coarse latent fingerprint: the row's ``latent_tuple`` (exact values) as canonical JSON."""
    return json.dumps(row.get("latent_tuple"), sort_keys=True, separators=(",", ":"))


def compute_latent_novel(data_dir: str | Path, skill: str) -> dict[str, Any]:
    """Eval ids whose latent fingerprint matches no train_sft/train_grpo row; written next to the splits."""
    train: set[str] = set()
    for split in TRAIN_SPLITS:
        path = split_path(data_dir, skill, split)
        if path.exists():
            train |= {latent_fingerprint(r) for r in read_jsonl(path)}
    out: dict[str, Any] = {"skill": skill, "train_splits": list(TRAIN_SPLITS), "n_train_fingerprints": len(train), "splits": {}}
    for split in EVAL_SPLITS:
        path = split_path(data_dir, skill, split)
        if not path.exists():
            continue
        rows = read_jsonl(path)
        novel = [r["id"] for r in rows if latent_fingerprint(r) not in train]
        out["splits"][split] = {"n": len(rows), "n_novel": len(novel), "novel_ids": novel}
    path = Path(data_dir) / skill / LATENT_NOVEL_FILE
    path.write_text(json.dumps(out) + "\n")
    return out


_NOVEL_CACHE: dict[tuple[str, str], dict[str, Any]] = {}


def latent_novel_ids(data_dir: str | Path, skill: str, split: str) -> set[str] | None:
    """Novel-latent eval ids for ``split`` (reads, or builds, ``<data>/<skill>/latent_novel.json``)."""
    key = (str(data_dir), skill)
    if key not in _NOVEL_CACHE:
        path = Path(data_dir) / skill / LATENT_NOVEL_FILE
        if path.exists():
            _NOVEL_CACHE[key] = json.loads(path.read_text())
        elif split_path(data_dir, skill, "train_sft").exists():
            _NOVEL_CACHE[key] = compute_latent_novel(data_dir, skill)
        else:
            return None
    entry = _NOVEL_CACHE[key]["splits"].get(split)
    return set(entry["novel_ids"]) if entry else None


__all__ = [
    "DEFAULT_SIZES",
    "compute_latent_novel",
    "latent_fingerprint",
    "latent_novel_ids",
    "EVAL_SPLITS",
    "LEAKAGE_KEYS",
    "exact_prompt_hash",
    "leakage_key",
    "FORBIDDEN_PROMPT_KEYS",
    "SKILLS",
    "SPLITS",
    "build_row",
    "check_public_prompt",
    "choose_sft_target",
    "completion_text",
    "design_latent_tuple",
    "load_split",
    "prompt_violations",
    "read_jsonl",
    "sha256_file",
    "split_path",
    "write_jsonl",
]
