"""Format-free option-likelihood scoring for multiple-choice evals (#81).

Generative accuracy mixes two things: whether the model knows the answer and
whether it emits the answer tag the parser expects. Base Qwen3-8B scores
0.0046 on LAB-Bench transfer with the generative parser, which is almost
certainly a format failure. This module ranks the options by log-likelihood
under the policy, with no generation and no answer tags, so format and skill
can be read apart.

Scoring modes (per item, the option with the highest score is the prediction):
  - `sum`        : sum of option-token log-probs given the question.
  - `mean`       : the same sum divided by the number of option tokens
                   (length-normalized; the default headline number).
  - `calibrated` : sum log p(option | question) - sum log p(option | null
                   prompt). This is the domain-conditional PMI of Holtzman
                   et al. (2021): it removes the prior that some option
                   strings are simply more likely.
  - `choices_only_mean` : length-normalized score with the question removed
                   and only the option list shown. A per-model shortcut
                   control, next to the no-model shortcuts in
                   `labeval.shortcuts` (longest option 0.332 on ProtocolQA).
  - `constrained_letter` : the generative LAB-Bench prompt with the answer tag
                   already opened (`[ANSWER]`) and the next token restricted
                   to the valid option letters. A constrained-decoding control
                   that keeps the prompt but removes the parse failure.

The refuse option ('Insufficient information ...') is excluded from the
likelihood modes by default (`refuse="exclude"`): a refusal string is short
and generic, so its likelihood says little about knowledge. The rate at which
the refusal would win if it were included is reported as
`refuse_win_rate_<mode>`. The constrained-letter control keeps the refusal
letter, matching the generative eval.

Everything here is evaluation only. LAB-Bench is never a training source.

    python -m labeval.likelihood --model tiny --benchmarks labbench --limit-per-subset 3
    python -m labeval.likelihood --model Qwen/Qwen3-8B --name base_qwen3_8b
    python -m labeval.likelihood --model Qwen/Qwen3-8B --adapter outputs/sft_seed0 --name sft_qwen3_8b
    python -m labeval.likelihood compare results/.../likelihood_base.json results/.../likelihood_sft.json
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import string
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Sequence

from posttrain.eval_suite import bootstrap_ci, mcnemar, paired_bootstrap

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "protocol_reasoning" / "likelihood"

MODES = ("sum", "mean", "calibrated", "choices_only_mean", "constrained_letter")
HEADLINE_MODE = "mean"

QUESTION_TEMPLATE = (
    "The following is a multiple choice question about biology.\n\n"
    "Question: {question}\n\n"
    "Answer:"
)
CHOICES_ONLY_TEMPLATE = (
    "The following are the answer options of a multiple choice question about biology. "
    "The question itself is hidden.\n\n"
    "Options:\n{options}\n\n"
    "Answer:"
)
NULL_PROMPT = "Answer:"

# Committed generative LAB-Bench transfer macros for Qwen3-8B
# (results/posttrain/README.md, ProtocolQA + CloningScenarios family mean).
COMMITTED_GENERATIVE_LABBENCH_MACRO = {
    "base": 0.0046,
    "sft": 0.3302,
    "mpo": 0.2712,
    "gdpo": 0.3455,
}
COMMITTED_GENERATIVE_SOURCE = "results/posttrain/README.md"

_LETTER_PREFIX_RE = re.compile(r"^\([A-Z]\)\s?")


@dataclass
class OptionItem:
    """One multiple-choice item with raw option strings (no letters)."""

    id: str
    benchmark: str
    family: str
    question: str
    options: list[str]
    gold: int
    refuse: int | None = None
    generative_prompt: str | None = None   # full generative prompt, used by the constrained-letter control
    letters: list[str] = field(default_factory=list)

    def content_indices(self) -> list[int]:
        return [i for i in range(len(self.options)) if i != self.refuse]


class LogLikelihoodScorer(Protocol):
    """Anything that returns (sum log p(continuation | context), n_tokens) per request."""

    def loglikelihood(self, requests: Sequence[tuple[str, str]]) -> list[tuple[float, int]]:
        ...


# ----------------------------------------------------------------------------- loaders


def labbench_option_items(
    families: Sequence[str] = ("ProtocolQA", "CloningScenarios"),
    *,
    seed: int = 0,
    limit_per_subset: int | None = None,
) -> list[OptionItem]:
    """LAB-Bench items in the same seeded option order as the generative eval."""
    from labeval.data import load
    from labeval.run import TEMPLATE

    out: list[OptionItem] = []
    for it in load(seed=seed, families=list(families), limit_per_subset=limit_per_subset):
        if it.images:
            continue
        options = [_LETTER_PREFIX_RE.sub("", c, count=1) for c in it.choices]
        letters = list(string.ascii_uppercase[: len(options)])
        out.append(OptionItem(
            id=it.id,
            benchmark="labbench",
            family=it.family,
            question=it.prompt_question,
            options=options,
            gold=letters.index(it.answer),
            refuse=letters.index(it.unsure),
            generative_prompt=TEMPLATE.format(question=it.prompt_question, answers="\n".join(it.choices)),
            letters=letters,
        ))
    return out


def bioprobench_pqa_option_items(*, split: str = "test", limit: int | None = None) -> list[OptionItem]:
    """BioProBench PQA items (no refuse option). Read from the local data dir; nothing is vendored here."""
    from bioenvs.base import load_json

    rows = load_json("PQA", split)
    if limit:
        rows = rows[:limit]
    out: list[OptionItem] = []
    for r in rows:
        choices = r["choices"]
        if isinstance(choices, str):
            choices = ast.literal_eval(choices)
        choices = [str(c) for c in choices]
        norm = [c.strip().lower() for c in choices]
        ans = str(r["answer"]).strip().lower()
        if ans not in norm:
            continue
        letters = list(string.ascii_uppercase[: len(choices)])
        out.append(OptionItem(
            id=str(r["id"]),
            benchmark="bioprobench_pqa",
            family="PQA",
            question=str(r["question"]),
            options=choices,
            gold=norm.index(ans),
            refuse=None,
            generative_prompt=None,
            letters=letters,
        ))
    return out


# ----------------------------------------------------------------------------- scoring


def _argmax(scores: dict[int, float]) -> int:
    # Ties resolve to the lowest option index so results are deterministic.
    best = max(scores.values())
    return min(i for i, v in scores.items() if v == best)


def score_items(
    items: Sequence[OptionItem],
    scorer: LogLikelihoodScorer,
    *,
    modes: Sequence[str] = MODES,
    context_fn=None,
    option_prefix: str = " ",
) -> list[dict[str, Any]]:
    """Score every option of every item and return one row per item.

    `context_fn(text) -> text` wraps contexts (e.g. a chat template). It is
    applied to every context, including the null prompt, so calibration
    subtracts like for like. `option_prefix` joins context and option text
    (a space for raw text; empty after a chat template's assistant header).
    """
    unknown = set(modes) - set(MODES)
    if unknown:
        raise ValueError(f"unknown modes {sorted(unknown)}; choose from {MODES}")
    wrap = context_fn or (lambda s: s)
    need_q = any(m in modes for m in ("sum", "mean", "calibrated"))
    need_null = "calibrated" in modes
    need_co = "choices_only_mean" in modes
    need_letter = "constrained_letter" in modes

    requests: list[tuple[str, str]] = []
    keys: list[tuple[int, str, int]] = []
    for ii, it in enumerate(items):
        q_ctx = wrap(QUESTION_TEMPLATE.format(question=it.question))
        null_ctx = wrap(NULL_PROMPT)
        co_ctx = wrap(CHOICES_ONLY_TEMPLATE.format(options="\n".join(f"- {o}" for o in it.options)))
        for oi, opt in enumerate(it.options):
            cont = option_prefix + opt
            if need_q:
                requests.append((q_ctx, cont))
                keys.append((ii, "q", oi))
            if need_null:
                requests.append((null_ctx, cont))
                keys.append((ii, "null", oi))
            if need_co:
                requests.append((co_ctx, cont))
                keys.append((ii, "co", oi))
        if need_letter and it.generative_prompt is not None:
            l_ctx = wrap(it.generative_prompt) + "[ANSWER]"
            for oi, letter in enumerate(it.letters):
                requests.append((l_ctx, letter))
                keys.append((ii, "letter", oi))

    results = scorer.loglikelihood(requests) if requests else []
    if len(results) != len(requests):
        raise RuntimeError(f"scorer returned {len(results)} results for {len(requests)} requests")
    raw: list[dict[str, dict[int, tuple[float, int]]]] = [dict() for _ in items]
    for (ii, kind, oi), res in zip(keys, results):
        raw[ii].setdefault(kind, {})[oi] = (float(res[0]), int(res[1]))

    rows: list[dict[str, Any]] = []
    for it, r in zip(items, raw):
        content = it.content_indices()
        every = list(range(len(it.options)))
        per_mode_all: dict[str, dict[int, float]] = {}
        if need_q:
            per_mode_all["sum"] = {i: r["q"][i][0] for i in every}
            per_mode_all["mean"] = {i: r["q"][i][0] / max(r["q"][i][1], 1) for i in every}
        if need_null:
            per_mode_all["calibrated"] = {i: r["q"][i][0] - r["null"][i][0] for i in every}
        if need_co:
            per_mode_all["choices_only_mean"] = {i: r["co"][i][0] / max(r["co"][i][1], 1) for i in every}

        row: dict[str, Any] = {
            "id": it.id,
            "benchmark": it.benchmark,
            "family": it.family,
            "n_options": len(it.options),
            "gold": it.gold,
            "refuse": it.refuse,
            "pred": {},
            "correct": {},
        }
        for mode in modes:
            if mode == "constrained_letter":
                if "letter" not in r:
                    continue
                scores = {i: r["letter"][i][0] for i in every}
                pred = _argmax(scores)
                row["pred"][mode] = pred
                row["correct"][mode] = pred == it.gold
                row["refused_constrained_letter"] = it.refuse is not None and pred == it.refuse
                continue
            scores_all = per_mode_all[mode]
            pred = _argmax({i: scores_all[i] for i in content})
            row["pred"][mode] = pred
            row["correct"][mode] = pred == it.gold
            if it.refuse is not None:
                row.setdefault("refuse_would_win", {})[mode] = _argmax(scores_all) == it.refuse
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------- reporting


def _ci(bits: list[bool], seed: int = 0, n_boot: int = 1000) -> dict[str, Any]:
    ci = bootstrap_ci([float(b) for b in bits], n_boot=n_boot, seed=seed)
    if ci.get("mean") is None:
        return ci
    return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in ci.items()}


def summarize(rows: Sequence[dict[str, Any]], *, n_boot: int = 1000, seed: int = 0) -> dict[str, Any]:
    """Accuracy with 95% percentile bootstrap CI per benchmark, family and mode."""
    out: dict[str, Any] = {}
    benchmarks = sorted({r["benchmark"] for r in rows})
    for bench in benchmarks:
        b_rows = [r for r in rows if r["benchmark"] == bench]
        modes = sorted({m for r in b_rows for m in r["correct"]}, key=MODES.index)
        fams = sorted({r["family"] for r in b_rows})
        block: dict[str, Any] = {"n": len(b_rows), "modes": {}}
        for mode in modes:
            m_rows = [r for r in b_rows if mode in r["correct"]]
            pooled = _ci([r["correct"][mode] for r in m_rows], seed=seed, n_boot=n_boot)
            per_fam = {
                f: _ci([r["correct"][mode] for r in m_rows if r["family"] == f], seed=seed, n_boot=n_boot)
                for f in fams
            }
            fam_means = [v["mean"] for v in per_fam.values() if v.get("mean") is not None]
            entry: dict[str, Any] = {
                "pooled": pooled,
                "families": per_fam,
                "family_macro": round(sum(fam_means) / len(fam_means), 6) if fam_means else None,
            }
            refuse_bits = [r["refuse_would_win"][mode] for r in m_rows if mode in r.get("refuse_would_win", {})]
            if refuse_bits:
                entry["refuse_win_rate"] = round(sum(refuse_bits) / len(refuse_bits), 6)
            if mode == "constrained_letter":
                entry["refuse_rate"] = round(
                    sum(bool(r.get("refused_constrained_letter")) for r in m_rows) / max(len(m_rows), 1), 6
                )
            block["modes"][mode] = entry
        out[bench] = block
    return out


def generative_gap(
    summary: dict[str, Any],
    *,
    arm: str,
    generative_macro: float | None = None,
    mode: str = HEADLINE_MODE,
) -> dict[str, Any]:
    """Generative-minus-likelihood gap on the LAB-Bench family macro.

    Uses the committed generative macro for `arm` unless one is passed. A
    large negative gap at base means the generative number was mostly a
    format failure.
    """
    lab = summary.get("labbench", {}).get("modes", {}).get(mode)
    gen = generative_macro if generative_macro is not None else COMMITTED_GENERATIVE_LABBENCH_MACRO.get(arm)
    if lab is None or gen is None or lab.get("family_macro") is None:
        return {"arm": arm, "mode": mode, "status": "not run"}
    return {
        "arm": arm,
        "mode": mode,
        "generative_macro": gen,
        "generative_source": COMMITTED_GENERATIVE_SOURCE if generative_macro is None else "passed in",
        "likelihood_macro": lab["family_macro"],
        "generative_minus_likelihood": round(gen - lab["family_macro"], 6),
        "status": "computed",
    }


def compare_arms(
    rows_a: Sequence[dict[str, Any]],
    rows_b: Sequence[dict[str, Any]],
    *,
    mode: str = HEADLINE_MODE,
    benchmark: str | None = None,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Per-item paired bootstrap CI and exact McNemar for arm A minus arm B."""
    def keyed(rows):
        return {
            (r["benchmark"], r["id"]): bool(r["correct"][mode])
            for r in rows
            if mode in r["correct"] and (benchmark is None or r["benchmark"] == benchmark)
        }

    a, b = keyed(rows_a), keyed(rows_b)
    shared = sorted(set(a) & set(b))
    bits_a = [a[k] for k in shared]
    bits_b = [b[k] for k in shared]
    return {
        "mode": mode,
        "benchmark": benchmark,
        "n_paired": len(shared),
        "paired_bootstrap": paired_bootstrap(bits_a, bits_b, n_boot=n_boot, seed=seed),
        "mcnemar": mcnemar(bits_a, bits_b),
    }


def check_kill_criterion(
    summary: dict[str, Any],
    *,
    shortcut: float = 0.332,
    base_generative: float = COMMITTED_GENERATIVE_LABBENCH_MACRO["base"],
    near_tol: float = 0.05,
) -> dict[str, Any]:
    """Issue #81 kill rule on ProtocolQA, evaluated on a base-model summary.

    Kill if base likelihood accuracy is at or below the longest-option
    shortcut AND the constrained-letter control is also near the generative
    base score.
    """
    modes = summary.get("labbench", {}).get("modes", {})
    pqa = (modes.get(HEADLINE_MODE, {}).get("families", {}) or {}).get("ProtocolQA", {})
    letter = modes.get("constrained_letter", {})
    lik = pqa.get("mean")
    con = letter.get("family_macro")
    if lik is None or con is None:
        return {"status": "not run"}
    below_shortcut = lik <= shortcut
    constrained_near_base = abs(con - base_generative) <= near_tol
    return {
        "status": "computed",
        "protocolqa_likelihood": lik,
        "shortcut_longest_chars": shortcut,
        "constrained_letter_macro": con,
        "base_generative_macro": base_generative,
        "kill": bool(below_shortcut and constrained_near_base),
    }


# ----------------------------------------------------------------------------- HF scorer


class HFLogLikelihoodScorer:
    """Batched teacher-forced log-likelihood under a causal LM (CPU or GPU)."""

    def __init__(self, model, tokenizer, *, batch_size: int = 8, max_length: int | None = None):
        self.model = model
        self.tokenizer = tokenizer
        self.batch_size = int(batch_size)
        from posttrain.batching import model_max_length

        self.max_length = int(max_length or min(model_max_length(model, tokenizer), 8192))

    def _encode(self, context: str, continuation: str) -> tuple[list[int], int]:
        tok = self.tokenizer
        ctx_ids = tok.encode(context, add_special_tokens=False)
        cont_ids = tok.encode(continuation, add_special_tokens=False)
        if not cont_ids:
            cont_ids = [tok.eos_token_id]
        if not ctx_ids:
            ctx_ids = [tok.eos_token_id]
        ids = ctx_ids + cont_ids
        if len(ids) > self.max_length:
            # Keep the continuation whole and drop the oldest context tokens.
            ids = ids[-self.max_length:]
        n_cont = min(len(cont_ids), len(ids) - 1)
        return ids, n_cont

    def loglikelihood(self, requests: Sequence[tuple[str, str]]) -> list[tuple[float, int]]:
        import torch

        from posttrain.batching import model_device

        dev = model_device(self.model)
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id
        encoded = [self._encode(c, x) for c, x in requests]
        order = sorted(range(len(encoded)), key=lambda i: -len(encoded[i][0]))
        out: list[tuple[float, int] | None] = [None] * len(encoded)
        was_training = self.model.training
        self.model.eval()
        with torch.no_grad():
            for start in range(0, len(order), self.batch_size):
                idx = order[start:start + self.batch_size]
                width = max(len(encoded[i][0]) for i in idx)
                ids = torch.full((len(idx), width), int(pad_id), dtype=torch.long)
                attn = torch.zeros((len(idx), width), dtype=torch.long)
                for row, i in enumerate(idx):
                    seq = encoded[i][0]
                    ids[row, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                    attn[row, : len(seq)] = 1
                logits = self.model(input_ids=ids.to(dev), attention_mask=attn.to(dev)).logits.float()
                logp = torch.log_softmax(logits[:, :-1, :], dim=-1)
                tgt = ids[:, 1:].to(dev)
                tok_lp = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                for row, i in enumerate(idx):
                    seq, n_cont = encoded[i]
                    end = len(seq) - 1
                    total = float(tok_lp[row, end - n_cont:end].sum().item())
                    out[i] = (total, n_cont)
        if was_training:
            self.model.train()
        return [o for o in out if o is not None]


def load_hf_scorer(
    model_name: str,
    *,
    adapter: str | None = None,
    batch_size: int = 8,
    dtype: str = "auto",
    seed: int = 0,
) -> tuple[HFLogLikelihoodScorer, Any]:
    """`tiny` builds the in-memory CPU smoke model; anything else goes through transformers."""
    if model_name == "tiny":
        from posttrain.tiny import build_tiny_lm

        model, tok = build_tiny_lm(seed=seed, n_positions=1024)
        return HFLogLikelihoodScorer(model, tok, batch_size=batch_size), tok
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    torch_dtype = {"auto": "auto", "bf16": torch.bfloat16, "fp32": torch.float32}[dtype]
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    return HFLogLikelihoodScorer(model, tok, batch_size=batch_size), tok


# ----------------------------------------------------------------------------- CLI


def run(argv: list[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description="Format-free option-likelihood eval (LAB-Bench, BioProBench PQA).")
    ap.add_argument("--model", required=True, help="HF model id, local path, or `tiny` for the CPU smoke LM")
    ap.add_argument("--adapter", default=None, help="optional PEFT/LoRA adapter directory")
    ap.add_argument("--name", default=None, help="arm name for the output file (default: model basename)")
    ap.add_argument("--arm", default=None, choices=sorted(COMMITTED_GENERATIVE_LABBENCH_MACRO),
                    help="compare against this committed generative LAB-Bench macro")
    ap.add_argument("--benchmarks", nargs="+", default=["labbench", "bioprobench_pqa"],
                    choices=["labbench", "bioprobench_pqa"])
    ap.add_argument("--families", nargs="+", default=["ProtocolQA", "CloningScenarios"])
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES))
    ap.add_argument("--limit-per-subset", type=int, default=None)
    ap.add_argument("--pqa-limit", type=int, default=None)
    ap.add_argument("--chat-template", action="store_true",
                    help="wrap every context in the tokenizer chat template (thinking disabled)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp32"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--output-dir", default=str(RESULTS_DIR))
    args = ap.parse_args(argv)

    from common.run_meta import build_run_meta

    items: list[OptionItem] = []
    if "labbench" in args.benchmarks:
        items += labbench_option_items(args.families, seed=args.seed, limit_per_subset=args.limit_per_subset)
    if "bioprobench_pqa" in args.benchmarks:
        items += bioprobench_pqa_option_items(split="test", limit=args.pqa_limit)

    scorer, tok = load_hf_scorer(args.model, adapter=args.adapter, batch_size=args.batch_size,
                                 dtype=args.dtype, seed=args.seed)
    context_fn = None
    if args.chat_template:
        from posttrain.gpu_eval import format_chat_prompt

        def context_fn(text: str) -> str:
            return format_chat_prompt(tok, text, enable_thinking=False)

    rows = score_items(items, scorer, modes=args.modes, context_fn=context_fn,
                       option_prefix="" if args.chat_template else " ")
    summary = summarize(rows, n_boot=args.n_boot, seed=args.seed)
    name = args.name or Path(args.model.rstrip("/")).name
    report: dict[str, Any] = {
        "meta": build_run_meta(
            sampling={"seed": args.seed},
            extra={
                "model": args.model,
                "adapter": args.adapter,
                "chat_template": bool(args.chat_template),
                "refuse_handling": "excluded from likelihood modes; kept in constrained_letter",
                "eval_only": True,
            },
        ),
        "name": name,
        "summary": summary,
        "rows": rows,
    }
    if args.arm:
        report["generative_gap"] = generative_gap(summary, arm=args.arm)
        if args.arm == "base":
            report["kill_check"] = check_kill_criterion(summary)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"likelihood_{name}.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(render_markdown(report), end="")
    print(f"wrote {out_path}")
    return report


def compare(argv: list[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description="Paired bootstrap between two likelihood eval outputs (A - B).")
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--mode", default=HEADLINE_MODE, choices=list(MODES))
    ap.add_argument("--benchmark", default=None)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args(argv)
    ra = json.loads(Path(args.a).read_text(encoding="utf-8"))["rows"]
    rb = json.loads(Path(args.b).read_text(encoding="utf-8"))["rows"]
    res = compare_arms(ra, rb, mode=args.mode, benchmark=args.benchmark, n_boot=args.n_boot)
    print(json.dumps(res, indent=2))
    return res


def render_markdown(report: dict[str, Any]) -> str:
    lines = [f"# Option-likelihood eval: {report.get('name')}", ""]
    for bench, block in report.get("summary", {}).items():
        lines += [f"## {bench} (n={block['n']})", "", "| mode | pooled acc | 95% CI | family macro |",
                  "|---|---:|---|---:|"]
        for mode, e in block["modes"].items():
            p = e["pooled"]
            if p.get("mean") is None:
                lines.append(f"| {mode} | not run | | |")
                continue
            fm = "" if e["family_macro"] is None else f"{e['family_macro']:.4f}"
            lines.append(f"| {mode} | {p['mean']:.4f} | {p['low']:.4f} to {p['high']:.4f} | {fm} |")
        lines.append("")
    gap = report.get("generative_gap")
    if gap and gap.get("status") == "computed":
        lines.append(
            f"Generative ({gap['generative_macro']:.4f}) minus likelihood ({gap['likelihood_macro']:.4f}) "
            f"= {gap['generative_minus_likelihood']:+.4f} for arm `{gap['arm']}`."
        )
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> Any:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "compare":
        return compare(argv[1:])
    return run(argv)


if __name__ == "__main__":
    main()
