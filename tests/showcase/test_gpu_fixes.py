"""Regression tests for the first H100 run: SFT forward hooks under --nvtx, vLLM start-up / teardown and the
HF fallback, the pinned-environment report, the GPU smoke stage, and baseline reuse."""

from __future__ import annotations

import contextlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from labpt.showcase.datasets import SKILLS, SPLITS

ROOT = Path(__file__).resolve().parents[2]
TINY = {"train_sft": 6, "train_grpo": 4, "dev": 4, "test_id": 3, "test_ood": 3}


def _script(name: str):
    path = ROOT / "scripts" / "showcase" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"showcase_fix_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class FakeNvtx:
    """``torch.cuda.nvtx`` stand-in: like the real one, push/pop return the range depth (an int)."""

    def __init__(self) -> None:
        self.depth = 0
        self.pushed: list[str] = []

    def range_push(self, name: str) -> int:
        self.pushed.append(name)
        self.depth += 1
        return self.depth - 1

    def range_pop(self) -> int:
        self.depth -= 1
        return self.depth


@pytest.fixture
def fake_cuda_nvtx(monkeypatch):
    """Make ``nvtx_context`` take its CUDA branch on CPU, with a fake NVTX module."""
    torch = pytest.importorskip("torch")
    nvtx = FakeNvtx()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "nvtx", nvtx)
    monkeypatch.setattr(torch.autograd.profiler, "emit_nvtx", lambda *a, **k: contextlib.nullcontext())
    return nvtx


# --------------------------------------------------------------------------- SFT + NVTX hooks (pilot_sft crash)


def test_int_returning_pre_hook_reproduces_the_pilot_sft_crash():
    """The hook pattern of the failed run: a pre-hook returning range_push's int replaces the positional args."""
    torch = pytest.importorskip("torch")
    from posttrain.tiny import build_tiny_lm

    model, _ = build_tiny_lm(seed=0, n_layer=2, n_embd=64, n_positions=64)
    nvtx = FakeNvtx()
    h = model.register_forward_pre_hook(lambda *_: nvtx.range_push("fwd"))
    ids = torch.tensor([[1, 2, 3]])
    with pytest.raises(TypeError, match="multiple values for argument 'input_ids'"):
        model(input_ids=ids, attention_mask=torch.ones_like(ids))
    h.remove()


def test_nvtx_context_keeps_forward_args_and_output(fake_cuda_nvtx):
    torch = pytest.importorskip("torch")
    from posttrain.tiny import build_tiny_lm

    train_sft = _script("train_sft")
    model, _ = build_tiny_lm(seed=0, n_layer=2, n_embd=64, n_positions=64)
    ids = torch.tensor([[1, 2, 3, 4]])
    with train_sft.nvtx_context(model, True):
        out = model(input_ids=ids, attention_mask=torch.ones_like(ids))
    assert hasattr(out, "logits") and out.logits.shape[:2] == (1, 4)
    assert fake_cuda_nvtx.pushed == ["fwd"] and fake_cuda_nvtx.depth == 0
    assert not model._forward_pre_hooks and not model._forward_hooks


def test_train_sft_runs_under_nvtx_hooks(fake_cuda_nvtx):
    """The exact pilot_sft call pattern: hooks registered on the loaded model, then train_sft calls it with kwargs."""
    pytest.importorskip("torch")
    from posttrain.sft import TOY_SFT, train_sft
    from posttrain.tiny import build_tiny_lm

    train_sft_cli = _script("train_sft")
    model, tok = build_tiny_lm(seed=0, n_layer=2, n_embd=64, n_positions=64)
    with train_sft_cli.nvtx_context(model, True):
        res = train_sft(TOY_SFT, steps=2, batch_size=4, micro_batch_size=2, model=model, tokenizer=tok)
    assert len(res["losses"]) == 2 and all(x == x for x in res["losses"])
    assert fake_cuda_nvtx.pushed.count("fwd") == 4 and fake_cuda_nvtx.depth == 0


def test_lora_with_gradient_checkpointing_and_nvtx_trains(fake_cuda_nvtx):
    """Real peft: gradient checkpointing enabled before LoRA wrapping (as train_sft.py does), NVTX hooks on the base model."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from posttrain.sft import TOY_SFT, train_sft
    from posttrain.tiny import build_tiny_lm

    train_sft_cli = _script("train_sft")
    model, tok = build_tiny_lm(seed=0, n_layer=2, n_embd=64, n_positions=64)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    with train_sft_cli.nvtx_context(model, True):
        res = train_sft(TOY_SFT, steps=3, batch_size=4, micro_batch_size=2, lr=1e-2, use_lora=True, model=model, tokenizer=tok)
    peft_model = res["model"]
    assert hasattr(peft_model, "peft_config") and 0 < res["trainable"] < res["n_parameters"]
    lora = {n: p for n, p in peft_model.named_parameters() if "lora_" in n}
    assert lora and all(p.grad is not None for p in lora.values())
    assert any("lora_B" in n and float(p.detach().abs().sum()) > 0 for n, p in lora.items())  # B left zero-init -> trained
    base = {n.replace("base_model.model.", "").replace(".base_layer", ""): p for n, p in peft_model.named_parameters() if "lora_" not in n}
    assert all(torch.equal(before[n], base[n]) for n in before if n in base)  # frozen base weights


def test_maybe_lora_enables_input_grads_under_gradient_checkpointing():
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    from posttrain.batching import maybe_lora
    from posttrain.tiny import build_tiny_lm

    model, _ = build_tiny_lm(seed=0, n_layer=2, n_embd=64, n_positions=64)
    model.gradient_checkpointing_enable()
    pm = maybe_lora(model, True)
    emb = pm.get_input_embeddings()
    import torch

    out = emb(torch.tensor([[1, 2]]))
    assert out.requires_grad


# --------------------------------------------------------------------------- generation engine (vLLM start-up, OOM)


@pytest.fixture
def ge(monkeypatch):
    import labpt.showcase.gen_engine as ge

    ge.close_engines()
    ge._VLLM_BROKEN.clear()
    monkeypatch.setitem(ge.engine_status, "calls", {})
    monkeypatch.setitem(ge.engine_status, "fallbacks", [])
    monkeypatch.setitem(ge.engine_status, "used", None)
    yield ge
    ge.close_engines()
    ge._VLLM_BROKEN.clear()


def test_prepare_vllm_env_uses_spawn(ge, monkeypatch):
    monkeypatch.delenv("VLLM_WORKER_MULTIPROC_METHOD", raising=False)
    monkeypatch.delenv("VLLM_ENABLE_V1_MULTIPROCESSING", raising=False)
    ge.prepare_vllm_env()
    import os

    assert os.environ["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"
    assert "VLLM_ENABLE_V1_MULTIPROCESSING" not in os.environ
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    ge.prepare_vllm_env(in_process=True)
    assert os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] == "0"


def _tiny(ge, monkeypatch):
    from posttrain.tiny import build_tiny_lm

    model, tok = build_tiny_lm(seed=0, n_layer=2, n_embd=64, n_positions=256)
    loads = []

    def load_model(path, device=None, dtype="auto"):
        loads.append(path)
        return model, tok

    import labpt.showcase.evaluation as ev

    monkeypatch.setattr(ev, "load_model", load_model)
    monkeypatch.setattr(ge, "vllm_available", lambda: True)
    return model, tok, loads


def test_vllm_start_failure_falls_back_once_and_records_engine(ge, monkeypatch):
    pytest.importorskip("torch")
    _, tok, loads = _tiny(ge, monkeypatch)
    starts = []

    class Broken:
        def __init__(self, *a, **k):
            starts.append(1)
            raise RuntimeError("Engine core initialization failed")

    monkeypatch.setattr(ge, "VLLMCore", Broken)
    g1 = ge.FastGenerator(None, tok, engine="auto", model_path="ckpt", max_context=256)
    assert g1.engine == "hf" and len(starts) == 1
    out = g1.generate(["a b c"], 6)
    assert ge.engine_status["used"] == "hf" and loads == ["ckpt"] and len(out[0]) == 1
    g2 = ge.FastGenerator(None, tok, engine="auto", model_path="ckpt", max_context=256)
    g2.generate(["a"], 4)
    assert len(starts) == 1 and loads == ["ckpt"]  # no second vLLM start, no second HF load
    assert ge.engine_report()["calls"] == {"hf": 2}


def test_vllm_engine_is_reused_and_shut_down_before_hf_loads(ge, monkeypatch):
    pytest.importorskip("torch")
    _, tok, loads = _tiny(ge, monkeypatch)
    made, closed = [], []

    class FakeCore:
        def __init__(self, *a, **k):
            made.append(self)
            self.fail = False

        def generate(self, enc, max_new, **k):
            if self.fail:
                raise RuntimeError("engine died")
            return [[{"ids": [5, 6], "hit_eos": False, "latency_s": 0.0}] for _ in enc]

        def close(self):
            closed.append(self)

    monkeypatch.setattr(ge, "VLLMCore", FakeCore)
    g1 = ge.FastGenerator(None, tok, engine="vllm", model_path="ckpt", max_context=256)
    g1.generate(["x"], 4)
    g2 = ge.FastGenerator(None, tok, engine="vllm", model_path="ckpt", max_context=256)
    assert len(made) == 1 and g2.core is g1.core and ge.engine_status["used"] == "vllm"
    made[0].fail = True
    g2.generate(["x"], 4)
    assert closed == made and not ge._VLLM_CORES  # dead engine shut down before the HF model was loaded
    assert ge.engine_status["used"] == "hf" and loads == ["ckpt"]
    # A new engine for another checkpoint releases the cached HF fallback model first.
    ge.FastGenerator(None, tok, engine="vllm", model_path="other", max_context=256)
    assert not ge._HF_MODELS and len(made) == 2


def test_hf_batched_generate_splits_batches_on_oom(ge, monkeypatch):
    torch = pytest.importorskip("torch")
    from posttrain.tiny import build_tiny_lm

    model, tok = build_tiny_lm(seed=0, n_layer=2, n_embd=64, n_positions=256)
    prompts = [tok.encode(p) for p in ("a b c", "d e", "f", "g h i j", "k")]
    ref = ge.hf_batched_generate(model, tok, prompts, 5, max_batch_rows=1)
    real = model.generate
    sizes = []

    def gen(*a, input_ids, **k):
        sizes.append(input_ids.shape[0])
        if input_ids.shape[0] > 1:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return real(*a, input_ids=input_ids, **k)

    monkeypatch.setattr(model, "generate", gen)
    out = ge.hf_batched_generate(model, tok, prompts, 5, max_batch_rows=8)
    assert sizes[0] == 5 and sizes.count(1) == 5
    assert [o["ids"] for o in out] == [o["ids"] for o in ref]
    monkeypatch.setattr(model, "generate", lambda *a, **k: (_ for _ in ()).throw(torch.cuda.OutOfMemoryError("out of memory")))
    with pytest.raises(torch.cuda.OutOfMemoryError):
        ge.hf_batched_generate(model, tok, prompts[:1], 5)


def test_batch_memory_estimate_bounds_batches(ge):
    pytest.importorskip("torch")
    from posttrain.tiny import build_tiny_lm

    model, _ = build_tiny_lm(seed=0, n_layer=2, n_embd=64, n_positions=256)
    one = ge.batch_memory_bytes(model, 1, 100, 50)
    assert ge.batch_memory_bytes(model, 4, 100, 50) == pytest.approx(4 * one, rel=0.01)
    assert ge.batch_memory_bytes(model, 1, 200, 50) > 2 * one  # attention scores grow with width squared
    lengths = [100] * 8
    assert ge._split_to_fit(model, [list(range(8))], lengths, 50, None) == [list(range(8))]
    assert ge._split_to_fit(model, [list(range(8))], lengths, 50, int(2.5 * one)) == [[0, 1], [2, 3], [4, 5], [6, 7]]


def test_rollout_engine_closes_failed_vllm_core(ge, monkeypatch):
    pytest.importorskip("torch")
    from posttrain.tiny import build_tiny_lm

    model, tok = build_tiny_lm(seed=0, n_layer=2, n_embd=64, n_positions=256)
    closed = []

    class FakeCore:
        def __init__(self, *a, **k):
            pass

        def sync_weights(self, m):
            raise RuntimeError("weight sync failed")

        def close(self):
            closed.append(1)

    monkeypatch.setattr(ge, "vllm_available", lambda: True)
    monkeypatch.setattr(ge, "VLLMCore", FakeCore)
    eng = ge.RolloutEngine("vllm", model_path="ckpt")
    rows = eng(model, tok, ["hi there"], None, 2, 4, 1.0, 0)
    assert len(rows) == 2 and eng.engine == "hf" and eng.core is None and closed == [1]
    assert ge.engine_status["used"] == "hf"


# --------------------------------------------------------------------------- pinned environment


def test_pins_are_exact_and_in_the_lock():
    env_report = _script("env_report")
    pins = env_report.read_pins(ROOT / "scripts/showcase/requirements-gpu.txt")
    for name in ("torch", "vllm", "transformers", "peft", "accelerate"):
        assert name in pins, name
    lock = env_report.read_pins(ROOT / "scripts/showcase/requirements-gpu.lock.txt")
    assert {n: lock.get(n) for n in pins} == pins
    assert env_report.version_matches("2.14.0", "2.14.0+cu130") and not env_report.version_matches("2.14.0", "2.14.1")
    res = env_report.check_pins({"torch": "2.14.0", "vllm": "0.36.0"}, {"torch": "2.14.0+cu130", "vllm": None})
    assert res["torch"]["ok"] and not res["vllm"]["ok"]


def test_env_report_writes_json(tmp_path):
    env_report = _script("env_report")
    pins = tmp_path / "pins.txt"
    pins.write_text("pyyaml\nnot-a-real-package==1.0\n")
    out = tmp_path / "env.json"
    assert env_report.main(["--pins", str(pins), "--out", str(out)]) == 0
    assert env_report.main(["--pins", str(pins), "--out", str(out), "--check"]) == 1
    info = json.loads(out.read_text())
    assert info["pins"]["not-a-real-package"]["ok"] is False and "torch" in info["packages"]


# --------------------------------------------------------------------------- GPU smoke stage and job wiring


def test_gpu_smoke_dry_run_mirrors_the_pilot_flags(capsys):
    smoke = _script("gpu_smoke")
    assert smoke.main(["--dry-run", "--allow-no-nsys"]) == 0
    out = capsys.readouterr().out
    sft = next(line for line in out.splitlines() if "[sft]" in line)
    for flag in ("--lora", "--gradient-checkpointing", "--nvtx", "--micro-batch-size 2", "--max-length 8192", "Qwen/Qwen3-1.7B"):
        assert flag in sft
    grpo = next(line for line in out.splitlines() if "[grpo]" in line)
    assert "--init-adapter" in grpo and "--engine auto" in grpo
    assert "[eval]" in out and "profile_nsys.sh" in out


def test_gpu_smoke_engine_check():
    smoke = _script("gpu_smoke")
    s = smoke.Smoke({"engine": "auto"}, type("A", (), {"work": "w", "results": "r", "allow_fallback": False})())
    assert s.engine_problems("eval", {"used": "vllm"}, "vllm") == []
    assert s.engine_problems("eval", {"used": "hf", "fallbacks": [{"reason": "boom"}]}, "vllm")
    assert s.engine_problems("eval", {}, "hf")


def test_run_lambda_smoke_stage_and_reuse_wiring():
    sh = (ROOT / "scripts/showcase/run_lambda.sh").read_text()
    order = [sh.index(f"\nstage {name} ") for name in ("setup", "data", "gpu_smoke", "leakage", "cpu_baselines", "pilot_sft")]
    assert order == sorted(order)
    assert "export VLLM_WORKER_MULTIPROC_METHOD=spawn" in sh
    assert "SMOKE_EXIT=5" in sh and "JOB_SMOKE_FAILED" in sh
    tail = sh[sh.index('if [[ "$STOP" == "$SMOKE_EXIT" ]]'):]
    smoke_branch = tail[: tail.index("\nfi\n")]
    assert '/JOB_STOPPED"' not in smoke_branch and '/JOB_DONE"' not in smoke_branch and 'exit "$SMOKE_EXIT"' in smoke_branch
    assert '> "$STAGES_DIR/JOB_SMOKE_FAILED"' in smoke_branch
    assert "requirements-gpu.txt" in sh and "requirements-gpu.lock.txt" in sh and "env_report.py" in sh
    assert "baseline_cache.py restore" in sh and 'REUSE_STAGES="${REUSE_STAGES:-cpu_baselines}"' in sh


# --------------------------------------------------------------------------- baseline reuse


@pytest.fixture(scope="module")
def tiny_baselines(tmp_path_factory):
    build = _script("build_datasets")
    data = tmp_path_factory.mktemp("fix_data")
    build.build(data, list(SKILLS), list(SPLITS), dict(TINY), workers=2, chunksize=1)
    build.dedupe_splits(data, list(SKILLS))
    res = tmp_path_factory.mktemp("fix_results")
    rb = _script("run_baselines")
    assert rb.main(["--data", str(data), "--out", str(res), "--workers", "1", "--splits", "dev"]) == 0
    import yaml

    cfg = yaml.safe_load((ROOT / "configs/showcase/pilot.yaml").read_text())
    cfg["data"] = str(data)
    cfg_path = tmp_path_factory.mktemp("fix_cfg") / "pilot.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    # One LLM arm per skill, built from reference outputs and scored with the real verifiers.
    from labpt.showcase.arms import write_records
    from labpt.showcase.datasets import load_split
    from labpt.showcase.evaluation import eval_record, summarize_with_subsets

    summ = json.loads((res / "baselines_summary.json").read_text())
    for skill in SKILLS:
        rows = load_split(data, skill, "dev")
        recs = [eval_record(r, "base_fs0_greedy", r["reference"], latency_s=0.0, truncated=False, n_tokens=10) for r in rows]
        write_records(res / "baselines" / skill / "dev" / "base_fs0_greedy.jsonl", recs)
        s = summarize_with_subsets(recs, skill, "dev", data)
        s.update(arm_type="llm", kind="base_llm", model=cfg["model"], few_shot=0, engine={"active": "vllm", "used": "vllm"})
        summ[skill]["dev"]["base_fs0_greedy"] = s
    (res / "baselines_summary.json").write_text(json.dumps(summ))
    (res / "token_budgets.json").write_text(json.dumps({s: {cfg["model"]: {"budget": 100}} for s in SKILLS}))
    return data, res, cfg_path


def _copy(src: Path, dst: Path) -> Path:
    import shutil

    shutil.copytree(src, dst)
    return dst


def test_baseline_reuse_roundtrip(tiny_baselines, tmp_path):
    _, res, cfg = tiny_baselines
    bc = _script("baseline_cache")
    prev = _copy(res, tmp_path / "prev")
    assert bc.main(["stamp", "--results", str(prev), "--config", str(cfg)]) == 0
    prov = json.loads((prev / bc.PROVENANCE).read_text())
    assert prov["stages"]["base_baselines"]["arms"][0]["engine"] == "vllm"
    assert prov["stages"]["cpu_baselines"]["arms"] and not prov["stages"]["large_baselines"]["arms"]
    dst = tmp_path / "new"
    dst.mkdir()
    for stage in ("cpu_baselines", "base_baselines"):
        assert bc.main(["restore", "--from", str(prev), "--to", str(dst), "--stage", stage, "--config", str(cfg)]) == 0
    assert bc.main(["check", "--from", str(prev), "--stage", "large_baselines", "--config", str(cfg)]) == 2
    summ = json.loads((dst / "baselines_summary.json").read_text())
    assert summ["protocol"]["dev"]["base_fs0_greedy"]["reused_from"]["source"] == str(prev)
    assert (dst / "baselines" / "protocol" / "dev" / "base_fs0_greedy.jsonl").exists()
    assert json.loads((dst / "token_budgets.json").read_text())["protocol"]


def test_baseline_reuse_rejects_tampered_or_engineless_outputs(tiny_baselines, tmp_path):
    _, res, cfg = tiny_baselines
    bc = _script("baseline_cache")
    prev = _copy(res, tmp_path / "prev")
    bc.main(["stamp", "--results", str(prev), "--config", str(cfg)])
    path = prev / "baselines" / "recovery" / "dev" / "base_fs0_greedy.jsonl"
    recs = [json.loads(x) for x in path.read_text().splitlines()]
    recs[0]["total"] = 0.123
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))
    problems, _ = bc.check(prev, "base_baselines", __import__("yaml").safe_load(Path(cfg).read_text()), 50)
    assert any("re-scoring" in p for p in problems)
    # A dropped record and a missing engine are caught too.
    path.write_text("".join(json.dumps(r) + "\n" for r in recs[1:]))
    summ = json.loads((prev / "baselines_summary.json").read_text())
    summ["design"]["dev"]["base_fs0_greedy"]["engine"] = {}
    (prev / "baselines_summary.json").write_text(json.dumps(summ))
    problems, _ = bc.check(prev, "base_baselines", __import__("yaml").safe_load(Path(cfg).read_text()), 50)
    assert any("records, summary says" in p for p in problems) and any("engine not recorded" in p for p in problems)


def test_baseline_reuse_requires_same_settings_and_code(tiny_baselines, tmp_path, monkeypatch):
    import yaml

    _, res, cfg_path = tiny_baselines
    bc = _script("baseline_cache")
    prev = _copy(res, tmp_path / "prev")
    bc.main(["stamp", "--results", str(prev), "--config", str(cfg_path)])
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    cfg["base_eval"]["n_dev"] = 7
    problems, _ = bc.check(prev, "base_baselines", cfg, 50)
    assert any("stage settings changed" in p for p in problems)
    cfg["base_eval"]["n_dev"] = yaml.safe_load(Path(cfg_path).read_text())["base_eval"]["n_dev"]
    real = bc.code_fingerprint
    monkeypatch.setattr(bc, "code_fingerprint", lambda rev=None: dict(real(rev), sha256="0" * 64,
                                                                     files={**real(rev)["files"], "src/labpt/showcase/env.py": "x"}))
    problems, _ = bc.check(prev, "cpu_baselines", cfg, 50)
    assert any("scoring/prompt code changed" in p and "env.py" in p for p in problems)
    assert "src/labpt/showcase/gen_engine.py" not in real()["files"]  # the engine is not part of the fingerprint
