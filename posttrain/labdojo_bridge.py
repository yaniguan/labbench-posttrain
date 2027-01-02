"""LabDojo bridge: text episodes, replay-verified rewards, and verified SFT data.

LabDojo (https://github.com/LabDojo/LabDojo) is an optional, external,
noncommercial dependency. It is never vendored here. Point LABDOJO_ROOT at a
checkout of the pinned commit, or install the pinned git URL
(`pip install -e '.[labdojo]'`). Nothing in this module imports LabDojo until
a function needs it, so `import posttrain.labdojo_bridge` always works.

What this module does, and only this:
  - wraps `labdojo.train.TrainEnv` episodes as chat text: the prompt comes from
    the public view, the model replies with one JSON decision per turn;
  - scores a sealed episode record only through `labdojo.train.verify_reward`,
    which replays the trial. A record that fails replay scores 0 and is counted;
  - records reference-policy demonstrations, keeps only verified passes, and
    writes them as this repo's SFT JSONL (`task`, `prompt` messages, `answer`);
  - builds single-turn GRPO prompts at the final decision point of a verified
    reference episode. The reward replays the prefix, steps the completion,
    seals the episode and calls `verify_reward`.

Tasks are the ones TrainEnv accepts in the installed LabDojo, enumerated at
runtime (`shipped_tasks`). See docs/LABDOJO_INTEGRATION.md for scope.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterable

from posttrain.rewards import RewardFunction, RewardOutput

LABDOJO_VERSION = "0.3.0"
LABDOJO_COMMIT = "840ac363757a082421c2ea2e1c584ecc3aaf1286"
LABDOJO_GIT_URL = f"git+https://github.com/LabDojo/LabDojo@{LABDOJO_COMMIT}"
LABDOJO_INSTALL = f'pip install "labdojo @ {LABDOJO_GIT_URL}"'
LABDOJO_LICENSE = "software: PolyForm Noncommercial 1.0.0; docs and 3D assets: CC BY-NC 4.0"

SFT_FORMAT = "labbench.labdojo.sft.v1"
DEFAULT_MAX_TURNS = 16
DECISION_KEYS = ("action", "submit", "stage")
CONTRACT = (
    "Reply to every turn with exactly one JSON object and no other text. "
    'Send {"action": {...}} to run one operation described above, '
    'or {"submit": {...}} with the answer fields described above to end the episode.'
)

_CACHE: dict[str, Any] = {}


class LabDojoUnavailable(ImportError):
    """LabDojo is not importable, or the importable copy is not the pinned version."""


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- locate LabDojo


def _labdojo_root() -> Path | None:
    raw = os.environ.get("LABDOJO_ROOT", "").strip()
    return Path(raw).expanduser().resolve() if raw else None


def _load() -> SimpleNamespace:
    """Import LabDojo once. LABDOJO_ROOT wins over an installed copy."""
    if "ld" in _CACHE:
        return _CACHE["ld"]
    root = _labdojo_root()
    if root is not None:
        if not (root / "labdojo" / "__init__.py").is_file():
            raise LabDojoUnavailable(f"LABDOJO_ROOT={root} is not a LabDojo checkout (no labdojo/__init__.py)")
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
    try:
        import labdojo
        from labdojo.evalkit.task import EXAMPLES
        from labdojo.simulator import theta
        from labdojo.train import EpisodeSpec, TrainEnv, verify_reward
        from labdojo.train.rollout import example_policy
    except ImportError as exc:
        raise LabDojoUnavailable(
            f"LabDojo is not installed. Set LABDOJO_ROOT to a checkout of {LABDOJO_COMMIT} or run: {LABDOJO_INSTALL}"
        ) from exc
    if root is not None and Path(labdojo.__file__).resolve().parent != root / "labdojo":
        raise LabDojoUnavailable(f"labdojo was already imported from {labdojo.__file__}, not LABDOJO_ROOT={root}")
    version = getattr(labdojo, "__version__", None)
    if version != LABDOJO_VERSION:
        raise LabDojoUnavailable(f"LabDojo {version} found; this bridge is pinned to {LABDOJO_VERSION} ({LABDOJO_COMMIT})")
    ld = SimpleNamespace(
        module=labdojo, EpisodeSpec=EpisodeSpec, TrainEnv=TrainEnv, verify_reward=verify_reward,
        example_policy=example_policy, theta=theta, EXAMPLES=tuple(EXAMPLES),
    )
    _CACHE["ld"] = ld
    return ld


def labdojo_available() -> bool:
    try:
        _load()
    except LabDojoUnavailable:
        return False
    return True


def _source_commit(package_dir: Path) -> str | None:
    """Commit of a git checkout, or the commit pip recorded for a git URL install."""
    checkout = package_dir.parent
    if (checkout / ".git").exists():
        try:
            out = subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip() or None
    try:
        from importlib.metadata import distribution

        text = distribution("labdojo").read_text("direct_url.json")
    except Exception:
        return None
    if not text:
        return None
    return (json.loads(text).get("vcs_info") or {}).get("commit_id")


def labdojo_status() -> dict[str, Any]:
    """Where LabDojo was found, its version and commit, or why it is missing."""
    status: dict[str, Any] = {"pinned_version": LABDOJO_VERSION, "pinned_commit": LABDOJO_COMMIT, "license": LABDOJO_LICENSE}
    try:
        ld = _load()
    except LabDojoUnavailable as exc:
        return {**status, "available": False, "reason": str(exc)}
    package_dir = Path(ld.module.__file__).resolve().parent
    commit = _source_commit(package_dir)
    return {
        **status,
        "available": True,
        "reason": None,
        "version": ld.module.__version__,
        "path": str(package_dir),
        "via": "LABDOJO_ROOT" if _labdojo_root() else "installed",
        "commit": commit,
        "commit_matches_pin": None if commit is None else commit == LABDOJO_COMMIT,
    }


# ---------------------------------------------------------------- tasks and seeds


def check_seed(seed: int) -> int:
    """TrainEnv only takes dev or public split seeds. Fail early with the reason."""
    split = _load().theta.split_of(seed)
    if split not in ("dev", "public"):
        raise ValueError(f"seed {seed} is in the {split!r} split; LabDojo training needs dev or public seeds")
    return seed


def training_seeds(n: int, start: int = 0) -> list[int]:
    """The first `n` seeds from `start` that LabDojo allows for training."""
    theta = _load().theta
    out, seed = [], start
    while len(out) < n:
        if theta.split_of(seed) in ("dev", "public"):
            out.append(seed)
        seed += 1
    return out


def shipped_tasks() -> tuple[str, ...]:
    """Tasks the installed TrainEnv accepts, found at runtime.

    Candidates are LabDojo's train task folders and evalkit EXAMPLES. A candidate is kept only
    if `TrainEnv.reset` accepts it, so this never lists a task the simulator cannot run.
    """
    if "tasks" in _CACHE:
        return _CACHE["tasks"]
    ld = _load()
    folder = Path(ld.module.__file__).resolve().parent / "train" / "tasks"
    names = sorted(p.name for p in folder.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))) if folder.is_dir() else []
    names += [n for n in ld.EXAMPLES if n not in names]
    seed = training_seeds(1)[0]
    kept = []
    for name in names:
        env = ld.TrainEnv()
        try:
            env.reset(ld.EpisodeSpec(name, seed))
        except ValueError:
            continue
        finally:
            env.close()
        kept.append(name)
    _CACHE["tasks"] = tuple(kept)
    return _CACHE["tasks"]


# ---------------------------------------------------------------- prompt and parsing


def initial_message(view: dict, max_turns: int) -> dict[str, str]:
    """Public instructions, task id, parameters and limits. No seed, answer or grader state."""
    brief = canonical({"task": view["task"]["id"], "parameters": view["parameters"], "limits": view["budget"]["limits"]})
    return {"role": "user", "content": f"{view['instructions'].rstrip()}\n\n{brief}\n{CONTRACT} At most {max_turns} turns."}


def feedback_message(step: Any) -> dict[str, str]:
    """The receipt of the last decision and the remaining budget. Wall time is left out so replay matches."""
    remaining = {k: v for k, v in step.view["budget"]["remaining"].items() if k != "wall_s"}
    return {"role": "user", "content": canonical({"receipt": step.receipt, "remaining": remaining})}


def render_chat(messages: list[dict], add_generation_prompt: bool = True) -> str:
    """Plain `role: content` lines, the same layout as the tiny model chat template."""
    text = "".join(f"{m['role']}: {m['content']}\n" for m in messages)
    return text + "assistant: " if add_generation_prompt else text


_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.S)


def parse_decision(text: str) -> dict | None:
    """The whole reply must be one JSON object with exactly one of action, submit or stage."""
    t = (text or "").strip()
    fence = _FENCE.fullmatch(t)
    if fence:
        t = fence.group(1).strip()
    if not t.startswith("{"):
        return None

    def _no_constants(token):
        raise ValueError(token)

    try:
        value = json.loads(t, parse_constant=_no_constants)
    except (ValueError, RecursionError):
        return None
    if not isinstance(value, dict) or len(value) != 1 or next(iter(value)) not in DECISION_KEYS:
        return None
    return value


def _completion_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion and isinstance(completion[-1], dict):
        return str(completion[-1].get("content", ""))
    return str(completion)


# ---------------------------------------------------------------- text episode


class LabDojoTextEpisode:
    """One TrainEnv episode as a chat. Call `finish()` to get the sealed record."""

    def __init__(self, task: str, seed: int, *, max_turns: int = DEFAULT_MAX_TURNS) -> None:
        ld = _load()
        if task not in shipped_tasks():
            raise ValueError(f"unknown LabDojo task {task!r}; shipped: {list(shipped_tasks())}")
        check_seed(seed)
        self.spec = ld.EpisodeSpec(task, seed, lang="en", max_turns=max_turns)
        self._env = ld.TrainEnv()
        self.view = self._env.reset(self.spec)
        self.messages: list[dict[str, str]] = [initial_message(self.view, max_turns)]
        self.decisions: list[dict | None] = []
        self.parse_failures = 0
        self.done = False

    @property
    def prompt(self) -> str:
        return render_chat(self.messages)

    def _step(self, decision: dict | None, content: str):
        if self.done:
            raise ValueError("episode already ended")
        step = self._env.step(decision)
        self.messages.append({"role": "assistant", "content": content})
        self.decisions.append(decision)
        self.view = step.view
        if step.terminated or step.truncated:
            self.done = True
        else:
            self.messages.append(feedback_message(step))
        return step

    def step_decision(self, decision: dict):
        """A decision object from a trusted policy. The assistant turn is its canonical JSON."""
        return self._step(decision, canonical(decision))

    def step_text(self, text: str):
        """Raw model text. Unparseable text still spends a turn, as in LabDojo."""
        decision = parse_decision(text)
        self.parse_failures += decision is None
        return self._step(decision, text)

    def finish(self) -> dict:
        return self._env.finish()

    def close(self) -> None:
        self._env.close()


def run_text_episode(task: str, seed: int, policy: Callable[[list[dict]], str], *, max_turns: int = DEFAULT_MAX_TURNS) -> dict:
    """Run a text policy (messages -> reply) to the end and return messages and the sealed record."""
    ep = LabDojoTextEpisode(task, seed, max_turns=max_turns)
    try:
        while not ep.done:
            ep.step_text(policy([dict(m) for m in ep.messages]))
        return {"messages": ep.messages, "record": ep.finish(), "spec": ep.spec, "parse_failures": ep.parse_failures}
    finally:
        ep.close()


def reference_episode(task: str, seed: int, *, max_turns: int = DEFAULT_MAX_TURNS) -> dict:
    """LabDojo's built-in reference policy on public views only."""
    ld = _load()
    ep = LabDojoTextEpisode(task, seed, max_turns=max_turns)
    try:
        policy = ld.example_policy(ep.spec, "reference", 0)
        previous = None
        while not ep.done:
            step = ep.step_decision(policy(json.loads(canonical(ep.view)), previous))
            previous = step.receipt
        return {"messages": ep.messages, "decisions": ep.decisions, "record": ep.finish(), "spec": ep.spec}
    finally:
        ep.close()


# ---------------------------------------------------------------- verified reward


class LabDojoVerifiedReward(RewardFunction):
    """reward(prompt, completion, meta) for `posttrain.grpo.train_grpo`.

    meta: labdojo_task, seed, max_turns, prefix_json (decisions before the
    completion) and prompt_sha256. The reward replays the prefix in a fresh
    TrainEnv, checks the history matches the prompt, steps the completion,
    seals the episode, and returns `verify_reward(...)["reward"]`. Anything
    that does not verify scores 0 and is counted in `self.counts`.
    """

    def __init__(self, *, strict_prompt: bool = True) -> None:
        self.strict_prompt = strict_prompt
        self.counts: dict[str, Any] = {
            "calls": 0, "verified": 0, "rejected": 0, "passed": 0,
            "parse_failures": 0, "prompt_mismatch": 0, "reasons": {},
        }

    def _reject(self, reason: str) -> None:
        self.counts["rejected"] += 1
        self.counts["reasons"][reason] = self.counts["reasons"].get(reason, 0) + 1

    def score_record(self, record: Any, spec: Any) -> dict | None:
        """The only scoring path. Returns LabDojo's grade, or None if the record does not verify."""
        try:
            grade = _load().verify_reward(record, spec)
        except Exception as exc:  # tampered or malformed records raise; a reward must not crash training
            self._reject(f"{type(exc).__name__}: {exc}"[:160])
            return None
        self.counts["verified"] += 1
        self.counts["passed"] += int(grade["reward"])
        return grade

    def score_completion(self, completion: Any, meta: dict, prompt: str | None = None) -> RewardOutput:
        self.counts["calls"] += 1
        text = _completion_text(completion)
        prefix = json.loads(meta["prefix_json"]) if isinstance(meta.get("prefix_json"), str) else list(meta.get("prefix") or [])
        ep = LabDojoTextEpisode(str(meta["labdojo_task"]), int(meta["seed"]), max_turns=int(meta.get("max_turns", DEFAULT_MAX_TURNS)))
        try:
            for decision in prefix:
                if ep.done:
                    break
                ep.step_decision(decision)
            rendered = ep.prompt
            mismatch = ep.done or (meta.get("prompt_sha256") not in (None, sha256_text(rendered))) or (
                self.strict_prompt and isinstance(prompt, str) and prompt != rendered
            )
            if mismatch:
                self.counts["prompt_mismatch"] += 1
                self._reject("prompt_mismatch")
                return RewardOutput(0.0, {"reward/strict_pass": 0.0}, {"parsed": False, "verified": False, "reason": "prompt_mismatch"})
            ep.step_text(text)
            parsed = ep.parse_failures == 0
            self.counts["parse_failures"] += int(not parsed)
            record = ep.finish()
        finally:
            ep.close()
        grade = self.score_record(record, ep.spec)
        value = float(grade["reward"]) if grade else 0.0
        return RewardOutput(
            value,
            {"reward/strict_pass": value},
            {
                "parsed": parsed, "verified": grade is not None,
                "status": None if grade is None else grade["status"],
                "score": None if grade is None else grade["score"],
                "record_sha256": record.get("sha256"),
            },
        )

    def __call__(self, prompt: str, completion: str, meta: dict) -> RewardOutput:
        return self.score_completion(completion, meta, prompt)

    def trl_reward_func(self) -> Callable[..., list[float]]:
        """TRL GRPOTrainer reward: dataset columns arrive as keyword lists."""

        def labdojo_verified_reward(prompts, completions, labdojo_task, seed, prefix_json, max_turns, prompt_sha256, **_: Any) -> list[float]:
            out = []
            for i, completion in enumerate(completions):
                meta = {"labdojo_task": labdojo_task[i], "seed": seed[i], "prefix_json": prefix_json[i],
                        "max_turns": max_turns[i], "prompt_sha256": prompt_sha256[i]}
                out.append(self.score_completion(completion, meta).value)
            return out

        return labdojo_verified_reward


# ---------------------------------------------------------------- GRPO prompts


def _resolve_tasks(tasks: Iterable[str] | None) -> list[str]:
    shipped = shipped_tasks()
    chosen = list(shipped) if tasks is None else list(tasks)
    unknown = [t for t in chosen if t not in shipped]
    if unknown:
        raise ValueError(f"unknown LabDojo tasks {unknown}; shipped: {list(shipped)}")
    return chosen


def build_grpo_prompts(tasks: Iterable[str] | None = None, seeds: Iterable[int] = (0, 1), *, max_turns: int = DEFAULT_MAX_TURNS) -> list[dict]:
    """Final-decision prompts from verified reference episodes, one per (task, seed).

    The prompt holds the reference history up to its last decision. The model writes that
    decision; `LabDojoVerifiedReward` replays and grades the whole episode.
    """
    scorer = LabDojoVerifiedReward()
    rows = []
    for task in _resolve_tasks(tasks):
        for seed in seeds:
            ep = reference_episode(task, seed, max_turns=max_turns)
            grade = scorer.score_record(ep["record"], ep["spec"])
            if not grade or not grade["reward"]:
                continue
            history = ep["messages"][:-1]
            prompt = render_chat(history)
            rows.append({
                "id": f"labdojo:{task}:{seed}:final",
                "prompt": prompt,
                "messages": history,
                "labdojo_task": task,
                "seed": seed,
                "max_turns": max_turns,
                "prefix_json": canonical(ep["decisions"][:-1]),
                "prompt_sha256": sha256_text(prompt),
            })
    return rows


# ---------------------------------------------------------------- demonstrations and SFT


def _rows_from_messages(messages: list[dict], *, task: str, source: str, meta: dict) -> list[dict]:
    """One SFT row per assistant turn: the history so far is the prompt."""
    rows = []
    turn = 0
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        rows.append({
            "id": f"labdojo:{source}:{task}:{meta.get('seed', meta.get('index'))}:turn{turn}",
            "task": f"labdojo_{task}",
            "source": source,
            "prompt": [dict(x) for x in messages[:i]],
            "answer": m["content"],
            "meta": {**meta, "turn": turn},
        })
        turn += 1
    return rows


def _write_jsonl(path: Path, rows: list[dict]) -> str:
    text = "".join(canonical(r) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8")
    return sha256_text(text)


def _dispatch_teacher_rows(out: Path, train_size: int, validation_size: int) -> tuple[list[dict], dict]:
    """LabDojo's own scripted dispatch teachers, generated, re-verified by LabDojo, then converted."""
    from labdojo.train.demonstrations import DataPlan, generate, verify_data

    folder = out / "labdojo_dispatch_teachers"
    if folder.exists():
        raise ValueError(f"{folder} exists; LabDojo writes each demonstration run to a new directory")
    summary = generate(str(folder), DataPlan(train_size=train_size, validation_size=validation_size))
    if verify_data(str(folder), summary["manifest_sha256"])["data_sha256"] != summary["data_sha256"]:
        raise ValueError("LabDojo demonstration archive failed re-verification")
    rows = []
    for index, line in enumerate((folder / "samples.jsonl").read_text(encoding="utf-8").splitlines()):
        rows += _rows_from_messages(json.loads(line)["messages"], task="dispatch", source="labdojo_dispatch_teachers",
                                    meta={"index": index, "manifest_sha256": summary["manifest_sha256"]})
    return rows, summary


def generate_demonstrations(
    out_dir: str | Path,
    *,
    tasks: Iterable[str] | None = None,
    seeds: Iterable[int] = (0, 1, 2, 3),
    task_seeds: dict[str, Iterable[int]] | None = None,
    max_turns: int = DEFAULT_MAX_TURNS,
    dispatch_teacher_scenarios: int = 0,
) -> dict:
    """Write sft.jsonl, records.jsonl (sealed LabDojo records) and manifest.json under `out_dir`.

    Only reference episodes that `verify_reward` grades as a pass become SFT rows.
    `task_seeds` optionally overrides the seed list for specific tasks (for example,
    giving more dev seeds to computation-heavy tasks such as colorimeter and queue, #105).
    `dispatch_teacher_scenarios > 0` also adds LabDojo's own selected dispatch teacher
    demonstrations (LabDojo's prompt wording, not this bridge's).
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / ".gitignore").write_text("*\n", encoding="ascii")
    seeds = list(seeds)
    resolved_tasks = _resolve_tasks(tasks)
    per_task_seeds: dict[str, list[int]] = {}
    for task in resolved_tasks:
        tseeds = list(task_seeds[task]) if (task_seeds and task in task_seeds) else list(seeds)
        for s in tseeds:
            check_seed(s)
        per_task_seeds[task] = tseeds
    scorer = LabDojoVerifiedReward()
    rows: list[dict] = []
    records: list[dict] = []
    per_task: dict[str, dict[str, int]] = {}
    for task in resolved_tasks:
        c = per_task.setdefault(task, {"episodes": 0, "verified": 0, "rejected": 0, "passed": 0, "failed": 0, "rows": 0})
        for seed in per_task_seeds[task]:
            ep = reference_episode(task, seed, max_turns=max_turns)
            c["episodes"] += 1
            grade = scorer.score_record(ep["record"], ep["spec"])
            if grade is None:
                c["rejected"] += 1
                continue
            c["verified"] += 1
            if not grade["reward"]:
                c["failed"] += 1
                continue
            c["passed"] += 1
            new = _rows_from_messages(ep["messages"], task=task, source="labdojo_reference",
                                      meta={"seed": seed, "max_turns": max_turns, "record_sha256": ep["record"]["sha256"]})
            c["rows"] += len(new)
            rows += new
            records.append({"task": task, "seed": seed, "max_turns": max_turns, "record": ep["record"]})
    teachers = None
    if dispatch_teacher_scenarios > 0:
        if "dispatch" not in shipped_tasks():
            raise ValueError("this LabDojo has no dispatch task")
        extra, summary = _dispatch_teacher_rows(out, dispatch_teacher_scenarios, max(1, dispatch_teacher_scenarios // 4))
        teachers = {"scenarios": dispatch_teacher_scenarios, "rows": len(extra), "labdojo_summary": summary}
        rows += extra
    manifest = {
        "format": SFT_FORMAT,
        "labdojo": labdojo_status(),
        "tasks": list(per_task),
        "seeds": seeds,
        "task_seeds": per_task_seeds,
        "max_turns": max_turns,
        "per_task": per_task,
        "dispatch_teachers": teachers,
        "totals": {
            "episodes": sum(c["episodes"] for c in per_task.values()),
            "verified": sum(c["verified"] for c in per_task.values()),
            "rejected": sum(c["rejected"] for c in per_task.values()),
            "passed": sum(c["passed"] for c in per_task.values()),
            "failed": sum(c["failed"] for c in per_task.values()),
            "sft_rows": len(rows),
        },
        "sft_sha256": _write_jsonl(out / "sft.jsonl", rows),
        "records_sha256": _write_jsonl(out / "records.jsonl", records),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def verify_demonstrations(out_dir: str | Path) -> dict:
    """Re-verify every sealed record and rebuild the reference SFT rows from the replayed decisions."""
    out = Path(out_dir)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    sft_text = (out / "sft.jsonl").read_text(encoding="utf-8")
    if sha256_text(sft_text) != manifest["sft_sha256"]:
        raise ValueError("sft.jsonl differs from the manifest digest")
    if sha256_text((out / "records.jsonl").read_text(encoding="utf-8")) != manifest["records_sha256"]:
        raise ValueError("records.jsonl differs from the manifest digest")
    stored = [json.loads(line) for line in sft_text.splitlines()]
    scorer = LabDojoVerifiedReward()
    rebuilt: list[dict] = []
    for line in (out / "records.jsonl").read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        ep = LabDojoTextEpisode(item["task"], item["seed"], max_turns=item["max_turns"])
        try:
            grade = scorer.score_record(item["record"], ep.spec)
            if not grade or not grade["reward"]:
                raise ValueError(f"record for {item['task']} seed {item['seed']} does not verify as a pass")
            for turn in item["record"]["training"]["turns"]:
                ep.step_decision(turn["decision"])
        finally:
            ep.close()
        rebuilt += _rows_from_messages(ep.messages, task=item["task"], source="labdojo_reference",
                                       meta={"seed": item["seed"], "max_turns": item["max_turns"],
                                             "record_sha256": item["record"]["sha256"]})
    reference = [r for r in stored if r["source"] == "labdojo_reference"]
    if canonical(reference) != canonical(rebuilt):
        raise ValueError("SFT rows differ from rows rebuilt by replaying the sealed records")
    return {"records": scorer.counts["verified"], "rows_rebuilt": len(rebuilt), "rows_total": len(stored)}


def load_sft_rows(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def to_posttrain_examples(rows: Iterable[dict]) -> list[dict]:
    """`posttrain.sft.train_sft` examples: rendered chat prompt, decision completion."""
    return [{"prompt": render_chat(r["prompt"]), "completion": r["answer"], "task": r["task"]} for r in rows]
