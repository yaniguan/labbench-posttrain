"""Small causal-LM verifier for (source step, IR step) pairs.

The model reads a prompt and scores each of the four label words; the label
with the highest log-probability wins and its softmax mass is the confidence.
Works with a base model or a LoRA adapter trained by
scripts/align/train_verifier.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

LABELS = ("entailed", "contradicted", "missing", "hallucinated")
TEMPLATE = ("Check the IR step against the source protocol step.\n"
            "SOURCE: {source}\nIR: {ir}\n"
            "Answer with one word: entailed, contradicted, missing or hallucinated.\nANSWER:")


def format_prompt(source: str, ir: str) -> str:
    return TEMPLATE.format(source=source.strip(), ir=ir.strip())


@dataclass
class SmallVerifier:
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    adapter: Optional[str] = None
    device: Optional[str] = None
    max_len: int = 384

    def __post_init__(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModelForCausalLM.from_pretrained(self.model_name, torch_dtype=torch.float32
                                                     if self.device == "cpu" else torch.bfloat16)
        if self.adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, self.adapter)
        self.model = model.to(self.device).eval()
        self.label_ids = [self.tok(" " + lab, add_special_tokens=False).input_ids[0] for lab in LABELS]

    def __call__(self, source: str, ir: str):
        return self.batch([(source, ir)])[0]

    def batch(self, pairs: list[tuple[str, str]]):
        from .align import Verdict
        torch = self.torch
        prompts = [format_prompt(s, i) for s, i in pairs]
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        enc = self.tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=self.max_len)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.no_grad():
            logits = self.model(**enc).logits[:, -1, :]
        sub = torch.log_softmax(logits.float(), dim=-1)[:, self.label_ids]
        probs = torch.softmax(sub, dim=-1)
        out = []
        for row in probs:
            k = int(row.argmax())
            out.append(Verdict(LABELS[k], float(row[k]), f"small:{self.model_name}"))  # type: ignore[arg-type]
        return out
