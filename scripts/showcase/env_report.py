"""Record the GPU environment in results/showcase/env.json and check it against the pinned versions.

Writes Python, torch (and its CUDA build), vLLM, transformers, peft, accelerate, tokenizers, the GPU
name and driver, and the Nsight Systems version, plus ``pins``: every ``name==version`` line of
``--pins`` with the installed version and whether it matches. Exit 1 when ``--check`` is given and a
pinned package is missing or has another version.

    PYTHONPATH=.:src python scripts/showcase/env_report.py --pins scripts/showcase/requirements-gpu.txt --check
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

PACKAGES = ("torch", "vllm", "transformers", "peft", "accelerate", "tokenizers", "safetensors", "huggingface-hub", "numpy",
            "triton", "flashinfer-python")


def read_pins(path: str | Path) -> dict[str, str]:
    pins = {}
    for line in Path(path).read_text().splitlines():
        m = re.match(r"^\s*([A-Za-z0-9_.\-]+)\s*==\s*([^\s#;]+)", line)
        if m:
            pins[m.group(1).lower().replace("_", "-")] = m.group(2)
    return pins


def installed(name: str) -> str | None:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def version_matches(pinned: str, found: str | None) -> bool:
    """``found`` equals ``pinned`` up to a local build tag (torch reports ``2.14.0+cu130`` for ``2.14.0``)."""
    return found is not None and (found == pinned or found.split("+", 1)[0] == pinned)


def check_pins(pins: dict[str, str], found: dict[str, str | None]) -> dict[str, dict[str, Any]]:
    return {name: {"pinned": v, "installed": found.get(name), "ok": version_matches(v, found.get(name))} for name, v in pins.items()}


def _cmd(args: list[str]) -> str | None:
    if shutil.which(args[0]) is None:
        return None
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=60).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def collect() -> dict[str, Any]:
    info: dict[str, Any] = {"python": platform.python_version(), "platform": platform.platform(),
                            "packages": {p: installed(p) for p in PACKAGES}}
    try:
        import torch

        info.update(torch=torch.__version__, torch_cuda=torch.version.cuda, cuda=torch.cuda.is_available(),
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except ImportError:
        info.update(torch=None, cuda=False, gpu=None)
    info["vllm"] = info["packages"]["vllm"] is not None
    info["peft"] = info["packages"]["peft"] is not None
    info["driver"] = _cmd(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    info["nsys"] = _cmd(["nsys", "--version"])
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pins", default="scripts/showcase/requirements-gpu.txt")
    ap.add_argument("--out", default="results/showcase/env.json")
    ap.add_argument("--check", action="store_true", help="exit 1 if a pinned package is missing or mismatched")
    args = ap.parse_args(argv)
    info = collect()
    pins = read_pins(args.pins)
    info["pins_file"] = args.pins
    info["pins"] = check_pins(pins, {n: installed(n) for n in pins})
    info["pins_ok"] = all(v["ok"] for v in info["pins"].values())
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps({k: info[k] for k in ("python", "torch", "torch_cuda", "gpu", "driver", "nsys", "pins_ok")}))
    bad = {n: v for n, v in info["pins"].items() if not v["ok"]}
    if bad:
        print(f"pinned packages missing or mismatched: {bad}", file=sys.stderr)
    return 1 if (args.check and bad) else 0


if __name__ == "__main__":
    sys.exit(main())
