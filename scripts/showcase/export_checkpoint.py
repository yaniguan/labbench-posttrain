"""Export a showcase checkpoint to a self-contained HF directory for serving or the demo.

Sources:
- ``--src DIR``: an HF model directory (copied/re-saved) or a LoRA adapter directory
  (``adapter_config.json``; merged into ``--base``, needs peft);
- ``--trainer-ckpt FILE``: a resumable ``posttrain.checkpoint`` file (``trainer.pt``) whose
  weights are loaded into ``--base`` (an HF id/path, or ``--tiny`` for the repo tiny LM).

Writes ``<out>/`` with weights (safetensors), tokenizer, and ``export.json``.

    PYTHONPATH=.:src python scripts/showcase/export_checkpoint.py --src runs/showcase/grpo_s0/hf --out exports/grpo_s0 --dtype bfloat16
    PYTHONPATH=.:src python scripts/showcase/export_checkpoint.py --trainer-ckpt runs/showcase/sft/trainer.pt --base Qwen/Qwen3-1.7B --out exports/sft
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", help="HF model dir or LoRA adapter dir")
    ap.add_argument("--trainer-ckpt", help="posttrain.checkpoint file (trainer.pt)")
    ap.add_argument("--base", help="base model id/path for an adapter or trainer checkpoint")
    ap.add_argument("--tiny", action="store_true", help="the base is the repo tiny LM")
    ap.add_argument("--tiny-context", type=int, default=512)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default=None, help="cast weights before saving, e.g. bfloat16")
    args = ap.parse_args(argv)
    if bool(args.src) == bool(args.trainer_ckpt):
        ap.error("give exactly one of --src or --trainer-ckpt")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from posttrain.checkpoint import load_checkpoint

    t0 = time.time()
    info: dict = {"src": args.src, "trainer_ckpt": args.trainer_ckpt, "base": args.base, "tiny": args.tiny}
    if args.src and (Path(args.src) / "adapter_config.json").exists():
        try:
            from peft import PeftModel
        except ImportError as exc:
            raise SystemExit("merging a LoRA adapter needs peft") from exc
        base = args.base or json.loads((Path(args.src) / "adapter_config.json").read_text())["base_model_name_or_path"]
        model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(base), args.src).merge_and_unload()
        tok = AutoTokenizer.from_pretrained(base)
        info["merged_lora"] = True
    elif args.src:
        model = AutoModelForCausalLM.from_pretrained(args.src)
        tok = AutoTokenizer.from_pretrained(args.src)
    else:
        if args.tiny:
            from posttrain.tiny import build_tiny_lm

            model, tok = build_tiny_lm(n_layer=2, n_embd=64, n_positions=args.tiny_context)
        elif args.base:
            model = AutoModelForCausalLM.from_pretrained(args.base)
            tok = AutoTokenizer.from_pretrained(args.base)
        else:
            ap.error("--trainer-ckpt needs --base or --tiny")
        blob = load_checkpoint(args.trainer_ckpt, model)
        info["trainer_step"] = blob.get("step")
        info["trainer_extra"] = blob.get("extra")
    if args.dtype:
        model = model.to(getattr(torch, args.dtype))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    info.update({"out": str(out), "n_parameters": sum(p.numel() for p in model.parameters()),
                 "dtype": str(next(model.parameters()).dtype), "wall_s": round(time.time() - t0, 2)})
    (out / "export.json").write_text(json.dumps(info, indent=1, default=str))
    print(f"exported -> {out} ({info['n_parameters']} params, {info['dtype']})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
