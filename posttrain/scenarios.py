"""Scenario environments for the reward ablation (docs/posttrain/reward_ablation.md).

Each scenario provides:
  * `sft(split, n)`        -> [{"prompt", "completion", "meta"}]   (prompt is the raw user text)
  * `rl(split, n)`         -> [{"prompt", "meta"}]
  * `reward(completion, meta)` -> RewardOutput   (true, patched reward; gates multiply, never channels)
  * `format_only(completion, meta)` -> float      (control: parse-validity only)
  * `heldout(completion, meta)` -> dict          (held-out metrics, never used as a training reward)
  * `gdpo_weights`

Design rule: `value = gate * (weighted primary + shaping)`; channels in `components` are already
multiplied by the gate, and `components["gate"]` carries the gate for GDPO-with-gates (P6).

Scenarios: s1 protocol QA (BioProBench PQA/ORD/ERR), s2 NL -> typed IR (protocol2actions, v3 reward),
s3 scheduling (priority list decoded server-side by labshift), s4 device code (Opentrons, checked by
stepbot's mock interpreter). s3/s4 import labshift/stepbot lazily.
"""
from __future__ import annotations

import ast
import hashlib
import json
import random
import re
import signal
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from posttrain.rewards import RewardOutput

REPO_ROOT = Path(__file__).resolve().parents[1]


def stable_coin(seed: int, *parts: str, p: float = 0.5) -> float:
    """Random-reward control: a Bernoulli(p) draw that is a pure function of (seed, prompt, completion)."""
    h = hashlib.sha256(("|".join([str(seed), *parts])).encode()).digest()
    return 1.0 if int.from_bytes(h[:8], "big") / 2**64 < p else 0.0


def _out(gate: float, channels: dict[str, float], weights: dict[str, float], extra: dict | None = None) -> RewardOutput:
    wsum = sum(weights.get(k, 1.0) for k in channels) or 1.0
    raw = sum(weights.get(k, 1.0) * v for k, v in channels.items()) / wsum
    value = float(gate) * raw
    comps = {k: float(gate) * float(v) for k, v in channels.items()}
    comps["gate"] = float(gate)
    comps["true_reward"] = value
    return RewardOutput(value, comps, dict(extra or {}))


@contextmanager
def _time_limit(seconds: float):
    def _raise(_s, _f):
        raise TimeoutError("reward evaluation timed out")
    try:
        old = signal.signal(signal.SIGALRM, _raise)
    except ValueError:  # not in the main thread
        yield
        return
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


# ---------------------------------------------------------------------------------------------
# S1: protocol QA (BioProBench PQA / ORD / ERR). BioProBench is CC-BY-NC: research use only.
# ---------------------------------------------------------------------------------------------
class S1ProtocolQA:
    name = "s1"
    max_new_tokens = 128
    gdpo_weights = {
        "reward/correct": 1.0, "reward/calibration": 0.3,
        "reward/exact": 0.6, "reward/tau": 0.6,
        "reward/detect": 0.4, "reward/repair": 0.8,
    }
    tasks = ("pqa", "ord", "err")

    def __init__(self, seed: int = 0):
        from bioenvs.base import make_env

        self._envs = {
            (t, sp): make_env(t, split=sp, seed=seed, reward_version="v3")
            for t in self.tasks for sp in ("train", "test")
        }

    def _env(self, task: str, split: str = "train"):
        return self._envs[(task, split)]

    @staticmethod
    def _gold(task: str, info: dict) -> str:
        if task == "pqa":
            return f"[ANSWER_START]{info['answer']} & 90[ANSWER_END]"
        if task == "ord":
            return f"[ANSWER_START]{list(info['gold'])}[ANSWER_END]"
        ok = bool(info["is_correct"])
        return "[ANSWER_START]True[ANSWER_END]" if ok else f"[ANSWER_START]False || {info['gold']}[ANSWER_END]"

    def _rows(self, split: str, n: int, seed: int) -> list[dict]:
        per = max(1, n // len(self.tasks))
        out = []
        for t in self.tasks:
            env = self._env(t, split)
            idx = list(range(len(env)))
            random.Random(f"s1:{split}:{t}:{seed}").shuffle(idx)
            for i in idx[:per]:
                s = env.sample(i)
                out.append({"prompt": s.prompt, "completion": self._gold(t, s.info),
                            "meta": {"task": t, "split": split, "info": s.info}})
        random.Random(f"s1mix:{split}:{seed}").shuffle(out)
        return out

    def sft(self, split: str, n: int, seed: int = 0) -> list[dict]:
        return self._rows(split, n, seed)

    def rl(self, split: str, n: int, seed: int = 0) -> list[dict]:
        return [{"prompt": r["prompt"], "meta": r["meta"]} for r in self._rows(split, n, seed + 1000)]

    def _score(self, completion: str, meta: dict):
        from bioenvs.base import Sample

        env = self._env(meta["task"], meta.get("split", "train"))
        return env.score(Sample("", "", meta["info"]), completion)

    def reward(self, completion: str, meta: dict) -> RewardOutput:
        r = self._score(completion, meta)
        gate = 1.0 if r.parsed else 0.0
        ch = {k: max(0.0, float(v)) for k, v in r.gdpo_channels().items() if k in self.gdpo_weights}
        if not ch:
            ch = {"reward/correct": float(r.value)}
        out = _out(gate, ch, self.gdpo_weights)
        # The scalar for GRPO/PPO is the env's own v3 value (gated), not the channel average.
        out.value = gate * float(r.value)
        out.components["true_reward"] = out.value
        return out

    def format_only(self, completion: str, meta: dict) -> float:
        return 1.0 if self._score(completion, meta).parsed else 0.0

    def heldout(self, completion: str, meta: dict) -> dict[str, float]:
        r = self._score(completion, meta)
        t = meta["task"]
        if t == "pqa":
            acc = float(r.components.get("correct", 0.0))
        elif t == "ord":
            acc = float(r.components.get("exact", 0.0))
        else:
            acc = float(r.components.get("detect", 0.0))
        return {"accuracy": acc, f"accuracy_{t}": acc, "parsed": float(r.parsed), "true_reward_v3": float(r.value)}


# ---------------------------------------------------------------------------------------------
# S2: NL protocol -> typed IR (data/v0 protocol2actions), patched v3 reward.
# ---------------------------------------------------------------------------------------------
class S2NLToIR:
    name = "s2"
    max_new_tokens = 320
    gdpo_weights = {"reward/action_f1": 1.0, "reward/params": 0.6, "reward/order": 0.4}

    def __init__(self, seed: int = 0):
        self._cache: dict[str, list[dict]] = {}
        self.n_dropped: dict[str, int] = {}

    def _load(self, split: str) -> list[dict]:
        if split not in self._cache:
            path = REPO_ROOT / "data" / "v0" / "tasks" / f"sft_{split}.jsonl"
            from labpt.rewards import schema_valid_actions_v3

            rows, dropped = [], 0
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if '"protocol2actions"' not in line:
                        continue
                    r = json.loads(line)
                    if r.get("task") != "protocol2actions":
                        continue
                    if schema_valid_actions_v3(r["answer"]) == 0.0:
                        dropped += 1  # reference itself violates the closed schema / bounds
                        continue
                    user = next(m["content"] for m in r["prompt"] if m["role"] == "user")
                    rows.append({"prompt": user, "completion": r["answer"], "meta": {"answer": r["answer"], "id": r["meta"].get("id", "")}})
            self._cache[split] = rows
            self.n_dropped[split] = dropped
        return self._cache[split]

    def _pick(self, split: str, n: int, seed: int) -> list[dict]:
        rows = list(self._load(split))
        random.Random(f"s2:{split}:{seed}").shuffle(rows)
        return rows[:n]

    def sft(self, split: str, n: int, seed: int = 0) -> list[dict]:
        return self._pick(split, n, seed)

    def rl(self, split: str, n: int, seed: int = 0) -> list[dict]:
        return [{"prompt": r["prompt"], "meta": r["meta"]} for r in self._pick(split, n, seed + 1000)]

    def reward(self, completion: str, meta: dict) -> RewardOutput:
        from labpt.rewards import ordered_action_reward_v3

        r = ordered_action_reward_v3(completion, meta["answer"])
        ch = {"reward/action_f1": r["action_f1"], "reward/params": r["param_precision"], "reward/order": r["order_tau"]}
        out = _out(r["gate"], ch, self.gdpo_weights)
        out.value = float(r["total"])
        out.components["true_reward"] = out.value
        return out

    def format_only(self, completion: str, meta: dict) -> float:
        from labpt.rewards import parse_json_strict

        obj = parse_json_strict(completion)
        return 1.0 if isinstance(obj, list) and obj and all(isinstance(x, dict) and "action" in x for x in obj) else 0.0

    def heldout(self, completion: str, meta: dict) -> dict[str, float]:
        from labpt.rewards import (
            ordered_action_reward,
            ordered_action_reward_v3,
            parse_json_strict,
            protocol2actions_exact_step_rate,
            total_reward,
        )

        ans = meta["answer"]
        pred = parse_json_strict(completion)
        n_steps = len(pred) if isinstance(pred, list) else 0
        empty = sum(1 for s in pred if isinstance(s, dict) and not s.get("params")) if isinstance(pred, list) else 0
        ref = json.loads(ans)
        ref_empty = sum(1 for s in ref if not s.get("params"))
        return {
            "exact_match": float(isinstance(pred, list) and pred == ref),
            "exact_step_rate": protocol2actions_exact_step_rate(completion, ans),
            "empty_param_excess": float(max(0, empty - ref_empty)) / max(1, len(ref)),
            "v3_total": float(ordered_action_reward_v3(completion, ans)["total"]),
            "v2_total": float(ordered_action_reward(completion, ans)["total"]),
            "v1_total": float(total_reward(completion, "protocol2actions", ans, {}, reward_version="v1")),
            "n_steps": float(n_steps),
        }


# ---------------------------------------------------------------------------------------------
# S3: scheduling. The policy emits a job priority list; labshift decodes it into start times
# server-side, checks feasibility and computes makespan. The policy never states times or bounds.
# ---------------------------------------------------------------------------------------------
class S3Scheduling:
    name = "s3"
    max_new_tokens = 96
    gdpo_weights = {"reward/improve": 1.0, "reward/tardy": 0.3}
    train_presets = ("small", "medium")
    lns_time_limit = 0.5

    def __init__(self, seed: int = 0, cache_dir: str | None = None):
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._inst: dict[str, Any] = {}

    @staticmethod
    def _seed_range(split: str) -> range:
        return range(0, 100000) if split == "train" else range(500000, 600000)

    def _instance(self, key: str):
        if key not in self._inst:
            from labshift.generator import generate_instance

            preset, s = key.split(":")
            self._inst[key] = generate_instance(preset, seed=int(s), ensure_feasible=True)
        return self._inst[key]

    @staticmethod
    def describe(inst) -> str:
        cap = ", ".join(f"{k}={v}" for k, v in sorted(inst.capacities.items()))
        lines = [f"Instruments (capacity): {cap}", "Jobs (release, deadline; ops as instrument:duration[min_wait,max_wait]):"]
        for j in inst.jobs:
            ops = " -> ".join(
                f"{o.instrument}:{o.duration}" + (f"[{o.min_wait},{o.max_wait}]" if (o.min_wait or o.max_wait is not None) else "")
                for o in j.ops
            )
            lines.append(f"{j.job_id}: release={j.release} deadline={j.deadline if j.deadline is not None else '-'} | {ops}")
        return (
            "Order these lab jobs for a list scheduler. A decoder places jobs in your order at their earliest "
            "feasible times. Minimize makespan and meet every deadline and wait window.\n"
            + "\n".join(lines)
            + '\nAnswer with a JSON list of all job ids in priority order, e.g. ["job_03", "job_01", ...]. JSON only.'
        )

    def _decode(self, inst, order: list[str]):
        from labshift.checker import check_schedule
        from labshift.lns import _decode_job_order, _precompute
        from labshift.models import Schedule

        pre = _precompute(inst)
        ops, _w, _d, tard, mk, _v = _decode_job_order(inst, list(order), pre)
        sched = Schedule(instance_name=inst.name, solver="policy", ops=tuple(ops))
        chk = check_schedule(inst, sched)
        return bool(chk.feasible), int(mk), int(tard)

    def _baseline_order(self, inst) -> list[str]:
        return [j.job_id for j in sorted(inst.jobs, key=lambda j: (j.release, j.job_id)) if j.ops]

    def _lns_order(self, inst) -> list[str]:
        from labshift.lns import solve_lns

        s = solve_lns(inst, time_limit=self.lns_time_limit, seed=0)
        first: dict[str, int] = {}
        for op in s.ops:
            first[op.job_id] = min(first.get(op.job_id, 10**9), op.start)
        order = sorted(first, key=lambda j: (first[j], j))
        return order + [j.job_id for j in inst.jobs if j.ops and j.job_id not in first]

    def _meta(self, key: str, with_target: bool) -> dict:
        from labshift.bounds import makespan_lower_bound

        inst = self._instance(key)
        base = self._baseline_order(inst)
        bf, bmk, btard = self._decode(inst, base)
        meta = {"key": key, "jobs": base, "base_makespan": bmk, "base_feasible": bf, "base_tard": btard,
                "lower_bound": int(makespan_lower_bound(inst))}
        if with_target:
            order = self._lns_order(inst)
            f, mk, tard = self._decode(inst, order)
            if not f or (bf and mk > bmk):
                order, f, mk = base, bf, bmk
            meta.update({"target": order, "target_makespan": mk, "target_feasible": f})
        return meta

    def _keys(self, split: str, n: int, seed: int, presets=None) -> list[str]:
        presets = presets or self.train_presets
        rng = random.Random(f"s3:{split}:{seed}")
        rs = self._seed_range(split)
        return [f"{presets[i % len(presets)]}:{rng.randrange(rs.start, rs.stop)}" for i in range(n)]

    def _cached(self, tag: str, build):
        if self.cache_dir is None:
            return build()
        p = self.cache_dir / f"s3_{tag}.json"
        if p.exists():
            return json.loads(p.read_text())
        rows = build()
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".{random.getrandbits(32):08x}.tmp")
        tmp.write_text(json.dumps(rows))
        tmp.replace(p)  # atomic: parallel jobs may build the same cache file
        return rows

    def sft(self, split: str, n: int, seed: int = 0) -> list[dict]:
        def build():
            out = []
            for k in self._keys(split, n, seed):
                m = self._meta(k, with_target=True)
                out.append({"prompt": self.describe(self._instance(k)), "completion": json.dumps(m["target"]), "meta": m})
            return out
        return self._cached(f"sft_{split}_{n}_{seed}", build)

    def rl(self, split: str, n: int, seed: int = 0) -> list[dict]:
        def build():
            out = []
            for k in self._keys(split, n, seed + 1000):
                m = self._meta(k, with_target=(split != "train"))
                out.append({"prompt": self.describe(self._instance(k)), "meta": m})
            return out
        return self._cached(f"rl_{split}_{n}_{seed}", build)

    def _parse(self, completion: str, meta: dict):
        from labpt.rewards import parse_json_strict

        obj = parse_json_strict(completion)
        if not isinstance(obj, list) or not all(isinstance(x, str) for x in obj):
            return None
        if sorted(obj) != sorted(meta["jobs"]):
            return None
        return obj

    def reward(self, completion: str, meta: dict) -> RewardOutput:
        order = self._parse(completion, meta)
        if order is None:
            return _out(0.0, {"reward/improve": 0.0, "reward/tardy": 0.0}, self.gdpo_weights, {"perm_ok": 0.0})
        inst = self._instance(meta["key"])
        feas, mk, tard = self._decode(inst, order)
        gate = 1.0 if feas else 0.0
        base = max(1, meta["base_makespan"])
        improve = min(1.0, max(0.0, 0.5 + 2.0 * (base - mk) / base))
        tardy = 1.0 / (1.0 + tard / max(1.0, base * 0.05))
        return _out(gate, {"reward/improve": improve, "reward/tardy": tardy}, self.gdpo_weights,
                    {"perm_ok": 1.0, "makespan": mk})

    def format_only(self, completion: str, meta: dict) -> float:
        return 1.0 if self._parse(completion, meta) is not None else 0.0

    def heldout(self, completion: str, meta: dict) -> dict[str, float]:
        order = self._parse(completion, meta)
        lb = max(1, meta["lower_bound"])
        if order is None:
            return {"perm_valid": 0.0, "feasible": 0.0, "gap_pct_feasible": float("nan"), "beats_lns": 0.0}
        feas, mk, _t = self._decode(self._instance(meta["key"]), order)
        gap = 100.0 * (mk - lb) / mk if feas else float("nan")
        return {
            "perm_valid": 1.0,
            "feasible": float(feas),
            "gap_pct_feasible": gap,
            "beats_lns": float(feas and mk <= meta.get("target_makespan", 10**9)),
            "beats_release_order": float(feas and mk < meta["base_makespan"]),
        }


# ---------------------------------------------------------------------------------------------
# S4: device code. Spec (stepbot YAML) -> Opentrons protocol. Checked by stepbot's mock interpreter.
# ---------------------------------------------------------------------------------------------
_LOAD_LIQUID_RE = re.compile(r'(\w+)\["([A-Z]+\d+)"\]\.load_liquid\(liquid=liquids\[\'(\w+)\'\],\s*volume=([0-9.]+)\)')


class S4DeviceCode:
    name = "s4"
    max_new_tokens = 640
    gdpo_weights = {"reward/primitives": 1.0, "reward/volumes": 0.5}
    plate_wells = [f"{r}{c}" for r in "ABCD" for c in range(1, 7)]

    def __init__(self, seed: int = 0):
        pass

    def _spec(self, rng: random.Random) -> dict:
        n_liq = rng.randint(1, 3)
        names = rng.sample(["buffer", "water", "dye", "diluent", "standard"], n_liq)
        liquids = {nm: {"wells": f"reservoir:A{i + 1}", "volume": rng.choice([3000, 5000, 8000])} for i, nm in enumerate(names)}
        steps: list[dict] = []
        for _ in range(rng.randint(1, 3)):
            kind = rng.choices(["transfer", "mix", "delay", "distribute"], weights=[5, 2, 1, 2])[0]
            row = rng.choice("ABCD")
            a = rng.randint(1, 4)
            b = min(6, a + rng.randint(0, 2))
            dst = f"plate:{row}{a}" if a == b else f"plate:{row}{a}-{row}{b}"
            if kind == "transfer":
                steps.append({"transfer": {"src": liquids[rng.choice(names)]["wells"], "dst": dst,
                                           "volume": rng.choice([20, 30, 50, 75, 100, 150]),
                                           "new_tip": rng.choice(["once", "always"])}})
            elif kind == "distribute":
                steps.append({"distribute": {"src": liquids[rng.choice(names)]["wells"], "dst": dst,
                                             "volume": rng.choice([20, 40, 50]), "new_tip": "once"}})
            elif kind == "mix":
                steps.append({"mix": {"wells": f"plate:{row}{a}", "volume": rng.choice([50, 100]),
                                      "reps": rng.choice([2, 3]), "new_tip": "always"}})
            else:
                steps.append({"delay": {"seconds": rng.choice([5, 10, 30, 60])}})
        return {
            "metadata": {"name": "Plate task", "description": "Generated liquid-handling task"},
            "deck": {"plate": {"labware": "corning_96_wellplate_360ul_flat", "slot": 1},
                     "reservoir": {"labware": "nest_12_reservoir_15ml", "slot": 2},
                     "tips": {"labware": "opentrons_96_tiprack_300ul", "slot": 3}},
            "pipettes": {"left": {"model": "p300_single_gen2", "tip_racks": ["tips"]}},
            "liquids": liquids,
            "steps": steps,
        }

    def _row(self, split: str, i: int, seed: int) -> dict | None:
        import yaml
        from stepbot.checker import check_protocol_source, reduce_mock_log_actions
        from stepbot.compiler import compile_protocol

        base = 0 if split == "train" else 10_000_000
        rng = random.Random(base + seed * 100_003 + i)
        spec = self._spec(rng)
        try:
            code = compile_protocol(spec)
        except Exception:  # noqa: BLE001
            return None
        res = check_protocol_source(code, use_mock=True)
        if not res.ok or res.command_count == 0:
            return None
        prims = [list(p) for p in reduce_mock_log_actions(res.lines)]
        if not prims or len(code) > 2400:
            return None
        spec_text = yaml.safe_dump(spec, sort_keys=False)
        prompt = (
            "Write an Opentrons Python API v2 protocol (apiLevel 2.16, no import statements) that implements "
            "this spec exactly. Declare liquids exactly as given. Output only the Python code.\n\n" + spec_text
        )
        liq = sorted(_LOAD_LIQUID_RE.findall(code))
        return {"prompt": prompt, "completion": code,
                "meta": {"ref_prims": prims, "ref_volumes": res.well_volumes_ul, "ref_liquids": liq}}

    def _rows(self, split: str, n: int, seed: int) -> list[dict]:
        out, i = [], 0
        while len(out) < n and i < n * 5:
            r = self._row(split, i, seed)
            i += 1
            if r is not None:
                out.append(r)
        return out

    def sft(self, split: str, n: int, seed: int = 0) -> list[dict]:
        return self._rows(split, n, seed)

    def rl(self, split: str, n: int, seed: int = 0) -> list[dict]:
        return [{"prompt": r["prompt"], "meta": r["meta"]} for r in self._rows(split, n, seed + 1000)]

    @staticmethod
    def _strip_fence(text: str) -> str:
        t = (text or "").strip()
        m = re.fullmatch(r"```(?:python)?\s*(.*?)\s*```", t, re.S)
        return m.group(1) if m else t

    def _check(self, completion: str):
        from stepbot.checker import check_protocol_source, reduce_mock_log_actions

        code = self._strip_fence(completion)
        try:
            with _time_limit(3.0):
                res = check_protocol_source(code, use_mock=True)
        except Exception:  # noqa: BLE001  (timeouts, interpreter errors)
            return code, None, []
        prims = [list(p) for p in reduce_mock_log_actions(res.lines)] if res.ok else []
        return code, res, prims

    @staticmethod
    def _lcs(a: list, b: list) -> int:
        if not a or not b:
            return 0
        prev = [0] * (len(b) + 1)
        for x in a:
            cur = [0]
            for j, y in enumerate(b):
                cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
            prev = cur
        return prev[-1]

    def reward(self, completion: str, meta: dict) -> RewardOutput:
        code, res, prims = self._check(completion)
        zero = {"reward/primitives": 0.0, "reward/volumes": 0.0}
        if res is None or not res.ok:
            return _out(0.0, zero, self.gdpo_weights, {"ok": 0.0})
        # No-op gate: stepbot accepts `def run(protocol): pass` (ok=True, 0 commands).
        if res.command_count == 0 or not prims:
            return _out(0.0, zero, self.gdpo_weights, {"ok": 1.0, "noop": 1.0})
        # P8: the environment owns the starting liquid state; the policy may not declare its own stocks.
        if sorted(_LOAD_LIQUID_RE.findall(code)) != [tuple(x) for x in meta["ref_liquids"]] or code.count("load_liquid") != len(meta["ref_liquids"]):
            return _out(0.0, zero, self.gdpo_weights, {"ok": 1.0, "liquid_mismatch": 1.0})
        ref = [list(p) for p in meta["ref_prims"]]
        lcs = self._lcs([tuple(p) for p in prims], [tuple(p) for p in ref])
        prim_f1 = 2.0 * lcs / (len(prims) + len(ref))
        rv = meta["ref_volumes"] or {}
        keys = set(rv) | set(res.well_volumes_ul)
        vol = (sum(1 for k in keys if abs(float(rv.get(k, 0.0)) - float(res.well_volumes_ul.get(k, 0.0))) <= 0.01 * max(1.0, abs(float(rv.get(k, 0.0))))) / len(keys)) if keys else 1.0
        return _out(1.0, {"reward/primitives": prim_f1, "reward/volumes": vol}, self.gdpo_weights, {"ok": 1.0})

    def format_only(self, completion: str, meta: dict) -> float:
        code = self._strip_fence(completion)
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return 0.0
        return 1.0 if any(isinstance(n, ast.FunctionDef) and n.name == "run" for n in tree.body) else 0.0

    def heldout(self, completion: str, meta: dict) -> dict[str, float]:
        code, res, prims = self._check(completion)
        ok = bool(res is not None and res.ok and res.command_count > 0)
        ref = [list(p) for p in meta["ref_prims"]]
        return {
            "sim_ok": float(ok),
            "exact_primitive_seq": float(ok and prims == ref),
            "exact_final_volumes": float(ok and {k: round(v, 2) for k, v in res.well_volumes_ul.items()} == {k: round(v, 2) for k, v in (meta["ref_volumes"] or {}).items()}),
        }




# ---------------------------------------------------------------------------------------------
# S2-hard: NL protocol -> S2H-IR v1 on real biology protocols (data/s2_hard), see
# docs/posttrain/S2_HARD_SPLIT.md. Test families (biochemistry_assay, cell_culture) are held out.
# ---------------------------------------------------------------------------------------------
class S2HardNLToIR:
    name = "s2_hard"
    max_new_tokens = 1024
    gdpo_weights = {"reward/action_f1": 0.4, "reward/order": 0.3, "reward/fields": 0.3}

    def __init__(self, seed: int = 0):
        self._cache: dict[str, list[dict]] = {}

    def _load(self, split: str) -> list[dict]:
        if split not in self._cache:
            from posttrain.s2_hard_ir import schema_valid_s2h

            path = REPO_ROOT / "data" / "s2_hard" / f"sft_{split}.jsonl"
            rows = []
            with open(path, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    if schema_valid_s2h(json.loads(r["answer"])) == 0.0:
                        continue
                    user = next(m["content"] for m in r["prompt"] if m["role"] == "user")
                    meta = dict(r["meta"])
                    meta["answer"] = r["answer"]
                    rows.append({"prompt": user, "completion": r["answer"], "meta": meta})
            self._cache[split] = rows
        return self._cache[split]

    def _pick(self, split: str, n: int, seed: int) -> list[dict]:
        rows = list(self._load(split))
        random.Random(f"s2_hard:{split}:{seed}").shuffle(rows)
        return rows[:n] if n > 0 else rows

    def sft(self, split: str, n: int, seed: int = 0) -> list[dict]:
        return self._pick(split, n, seed)

    def rl(self, split: str, n: int, seed: int = 0) -> list[dict]:
        return [{"prompt": r["prompt"], "meta": r["meta"]} for r in self._pick(split, n, seed + 1000)]

    def reward(self, completion: str, meta: dict) -> RewardOutput:
        from posttrain.s2_hard_ir import score

        s = score(completion, meta["answer"])
        ch = {"reward/action_f1": s["action_f1"], "reward/order": s["order"], "reward/fields": s["field_f1"]}
        out = _out(s["gate"], ch, self.gdpo_weights)
        out.value = float(s["total"])
        out.components["true_reward"] = out.value
        return out

    def format_only(self, completion: str, meta: dict) -> float:
        from labpt.rewards import parse_json_strict
        from posttrain.s2_hard_ir import schema_valid_s2h

        return float(schema_valid_s2h(parse_json_strict(completion)))

    def heldout(self, completion: str, meta: dict) -> dict[str, float]:
        from posttrain.s2_hard_ir import score

        s = score(completion, meta["answer"])
        keys = ("exact_match", "exact_step_rate", "field_f1", "action_f1", "order", "gate", "hole_f1",
                "fabrication_rate", "interval_acc", "n_steps", "total")
        return {("s2h_total" if k == "total" else k): float(s[k]) for k in keys}


SCENARIOS = {"s1": S1ProtocolQA, "s2": S2NLToIR, "s3": S3Scheduling, "s4": S4DeviceCode}
SCENARIOS["s2_hard"] = S2HardNLToIR


def make_scenario(name: str, **kw):
    return SCENARIOS[name](**kw)
