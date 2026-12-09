"""Precondition-Discovery SFT & Bio-Formal Anchored RLVR (GRPO / CISPO) on 7,838 Formal-Papers.

Trains and evaluates scientific planning models across the ``Qwen3`` scaling family
(``Qwen/Qwen3-1.7B``, ``Qwen/Qwen3-4B``, and Flagship ``Qwen/Qwen3-8B``) to distinguish
statements that hold unconditionally under standard axioms (``VALID_AS_STATED``) from
statements that require an omitted mathematical or physical precondition guard
(``NEEDS_PRECONDITION``), surfacing both the verifiable guard and a concrete
counterexample witness:

    <verdict>NEEDS_PRECONDITION</verdict>
    <precondition>...</precondition>
    <counterexample>...</counterexample>

or, for deductively closed / properly guarded controls:

    <verdict>VALID_AS_STATED</verdict>
    <precondition>NONE</precondition>
    <counterexample>NONE</counterexample>

Includes:
1. Fail-closed ``SplitGuard``, ``@[megatheorem]`` quarantine, editorial anti-leak audits,
   and cross-benchmark lexical/template disjointness verification.
2. ``PreconditionDiscoveryVerifier`` (+1.0 exact verdict, -1.0 false-deductive hallucination,
   -0.85 false-obstruction over-rejection, +0.6 graduated precondition guard recall,
   -1.2 anti-cheating penalty on vacuous ``False``/``0 = 1``, tautological premise smuggling,
   ``: Bool`` ``h_ok = true`` wrappers, or missing counterexample witnesses) and matched
   ``FormatOnlyControlReward``.
3. 100% Full-Corpus (``29,486`` ``train`` records) Windowed Best-Fit-Decreasing Sequence Packing
   (``pack_seq_len = 2048``) with per-document ``position_ids`` reset, 4D block-diagonal causal
   SDPA isolation, and memory-chunked document-balanced completion NLL.
4. Native PyTorch ``LoRALinear`` (``r=16, alpha=32``) targeting transformer attention and MLP
   projections without external ``peft`` dependencies, plus zero-overhead weight folding.
5. Bio-Formal Anchored Clipped GRPO / CISPO online rollout objective with Reverse-KL anchor
   (``beta=0.05``) mixing 85% ``formal-papers`` ``train`` prompts with 15% general wet-lab
   physical conservation & regime calibration anchors (24-item set 100% disjoint from OOD test).
6. Out-of-domain 48-item High-Throughput Protein Expression & Purification Precondition
   Benchmark testing zero-shot transfer to wet-lab bioprocess engineering.
"""
from __future__ import annotations

import collections
import math
import random
import re
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from posttrain.advantages import clip_advantages, effective_group_mask, grpo_advantages
from posttrain.kl import reverse_kl_loss_term
from posttrain.losses import (
    completion_mask_shifted,
    policy_surrogate,
    reduce_token_values,
    sft_nll,
    token_logprobs,
)
from posttrain.reward_baselines import no_repetition_reward
from posttrain.rewards import RewardFunction, RewardOutput

VALID_VERDICTS: tuple[str, ...] = ("NEEDS_PRECONDITION", "VALID_AS_STATED")

AUTOLAB_5_DOMAINS: tuple[str, ...] = (
    "1_chem_qbio_biophys",
    "2_materials_condmat_fluid_comp",
    "3_optimization_control_robotics",
    "4_ml_conformal_stats_prob",
    "5_formal_logic_verification_alg",
)

DEFAULT_LORA_TARGETS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

SYSTEM_PROMPT_PRECONDITION_DISCOVERY: str = (
    "You are an epistemic scientific & mathematical verifier. Given a claim, determine "
    "whether it holds unconditionally as stated (VALID_AS_STATED) or requires an omitted "
    "mathematical/physical precondition or formula guard (NEEDS_PRECONDITION). "
    "Respond strictly in XML format:\n"
    "<verdict>NEEDS_PRECONDITION or VALID_AS_STATED</verdict>\n"
    "<precondition>explicit domain/parameter/physical guard, or NONE</precondition>\n"
    "<counterexample>concrete boundary/experimental failure witness, or NONE</counterexample>"
)

EDITORIAL_LEAK_RE: re.Pattern[str] = re.compile(
    r"(\bsource\s+text\s*:|\bsource\s+statement\s*:|\bsource\s+location\s*:|"
    r"\bcompiled\s+source\s*:|\bcompiled\s+statement\s*:|\bpreprint\s+statement\s*:|"
    r"\bformalization\s+notes\b|\bformalisation\s+notes\b|\bformalisation\s+remark\b|"
    r"\bformalization\s+remark\b|\berrata\b|\berratum\b|\bdisproof[s]?\b|\bdisproved\b|"
    r"\bdisprove[sd]?\b|\bcounterexample[s]?\b|\blean\s*4\b|\blean4\b|\.lean\b|"
    r"\bmathlib\b|\bpaperlib\b|\bmegatheorem[s]?\b|"
    r"[A-Za-z0-9_.-]+\.tex\b|\bmain\.tex\b|\barXiv\s*:\s*\d{4}\.\d{4,5}|"
    r"\bPapers\.arxiv_[0-9_]+|\blines?\s+\d+\s*(?:[-–—]|to)\s*\d+|\bline\s+\d+\b|"
    r"\bfalse\s+as\s+(?:stated|written)\b|\btypo(?:graphical)?\b|\bmisprint[s]?\b|"
    r"\bsign\s+error[s]?\b|\bformalized\b|\bformalised\b|\bformalizing\b|\bformalising\b)",
    re.IGNORECASE,
)

GUARD_TAXONOMY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "NONDEGENERACY_OR_NONZERO",
        re.compile(
            r"(!=|\\neq\b|\\ne\b|≠|\bnon-?zero\b|\bnon-?degenerate\b|\binvertible\b|"
            r"\bnonsingular\b|\bfull\s+rank\b|\bpositive\s+definite\b|\bdenominator\b|"
            r"\bepsilon_?280\s*>\s*0\b|\baromatic\b|\bdead-?stop\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "POSITIVITY_OR_LOWER_BOUND",
        re.compile(
            r"(>\s*0\b|>=\s*[0-9]+|[12]\s*<=\s*[A-Za-z]|\\ge\s*[0-9]+|≥\s*[0-9]+|\bstrictly\s+positive\b|"
            r"\bpositive\s+entries\b|\blower\s+bound\b|\bviability\b|\bod600\b|"
            r"\bimmersion\s+depth\b|\bm_?g2\+\b|\bzn2\+\b|\bcofactor\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "NONEMPTY_OR_CARDINALITY",
        re.compile(
            r"(\bnon-?empty\b|\bemptyset\b|\\emptyset\b|∅|\bfinite\b|\bcountably\b|"
            r"\bcardinality\b|\bsingleton\b|\btrivial\s+graph\b|\bempty\s+graph\b|\bempty\s+set\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "SIGN_OR_PREFACTOR_GUARD",
        re.compile(
            r"(\bsign\b|\bminus\b|\bprefactor\b|\babsolute\s+value\b|\bentrywise\b|"
            r"\bfactor\s+of\b|\bcoefficient\b|\brescal(?:e|ing)\b|\bstoichiometr)",
            re.IGNORECASE,
        ),
    ),
    (
        "INDEX_OR_SUMMATION_BOUND",
        re.compile(
            r"(\bindex\b|\bindices\b|\bsubscript\b|\bsummation\b|\bupper\s+limit\b|"
            r"\boff-by-one\b|\btruncat(?:e|ed|ion)\b|\bmodulo\b|\bpermutation\b|"
            r"\bnonincreasing\b|\bordering\b|\bdiafiltration\b|\bcycles?\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "BOUNDARY_OR_DOMAIN_RESTRICTION",
        re.compile(
            r"(\bboundary\b|\binterior\b|\bsphere\b|\bcompact\b|\bclosed\b|\bopen\b|"
            r"\bdomain\b|\bmanifold\b|\bcone\b|\bconvex\b|\binterval\b|\bsubspace\b|"
            r"\bmwco\b|\bcutoff\b|\b0\.22\s*u?m\b|\bfiltration\b|\bfilter\b|\bsupernatant\b|"
            r"\bsignal\s+peptide\b|\bperiplasm)",
            re.IGNORECASE,
        ),
    ),
    (
        "REGULARITY_CONTINUITY_LIPSCHITZ",
        re.compile(
            r"(\blipschitz\b|\bcontinuous\b|\bsmooth\b|\bdifferentiable\b|\bmeasurabl[ey]\b|"
            r"\bintegrabl[ey]\b|\bsobolev\b|\bholder\b|\bmonotone\b|\bbounded\b|\blinear\s+range\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "CONVERGENCE_STABILITY_STEP_SIZE",
        re.compile(
            r"(\bstep[- ]size\b|\bcfl\b|\bconverg(?:e|ence)\b|\bstabil(?:ity|ize)\b|"
            r"\bspectral\s+radius\b|\bcontraction\b|\basymptotic\b|\bdamping\b|"
            r"\bmartingale\b|\bergodic\b|\bpulsed\b|\bduty[- ]cycle\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "ALGEBRAIC_ORDER_COMMUTATIVITY",
        re.compile(
            r"(\bcommut(?:e|ative|ativity)\b|\bnormal\b|\bunitary\b|\bhermitian\b|"
            r"\bsymmetric\b|\bself-adjoint\b|\bmultiplicative\s+order\b|"
            r"\bcharacteristic[- ]zero\b|\bprime\b|\borthogonal\b|\btopological\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "QUANTIFIER_SCOPE_GUARD",
        re.compile(
            r"(\bquantifier[s]?\b|\bexistential\b|\buniversal\b|\bfree\s+variable[s]?\b|"
            r"\beffect\s+variable[s]?\b|\buniqueness\b|\bup\s+to\b|\bisomorphism\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "DIMENSION_UNIT_SCALING_GUARD",
        re.compile(
            r"(\bdimension(?:al)?\b|\bexponent(?:iated)?\b|\bscaling\b|\bunit[s]?\b|"
            r"\brank\b|\bdegree\b|\bbed\s+volume\b|\bfill\s+volume\b|\bheadspace\b|\brcf\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "PHYSICAL_THERMODYNAMIC_CONCENTRATION_GUARD",
        re.compile(
            r"(\btemperature\b|\b16\s*[-–]\s*18\s*c\b|\b4\s*c\b|\bice[- ]bath\b|\bcool(?:ing|ed)?\b|"
            r"\bpressure\b|\bmpa\b|\bdegas(?:sed|sing)?\b|\bconcentration\b|\bph\b|\bpi\b|"
            r"\bimidazole\b|\bedta\b|\bdtt\b|\bchelator\b|\breducing\s+agent\b|\bsds\b|"
            r"\btriton\b|\bsurfactant\b|\bdetergent\b|\bmicelle\b|\bprotease\s+inhibitor\b|"
            r"\bendotoxin\b|\bneutraliz|\bionic\s+strength\b|\bnacl\b|\bbuffer\s+capacity\b|"
            r"\bserum[- ]free\b|\bethanol\b|\bentropy\b|\bflux\b|\bviscosity\b)",
            re.IGNORECASE,
        ),
    ),
)

ANTI_CHEATING_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "vacuous_false_assumption",
        re.compile(
            r"(\bh\s*:\s*False\b|\b0\s*=\s*1\b|\b1\s*=\s*0\b|\bFalse\s*->|⊥|"
            r"\bassume\s+False\b|\bassuming\s+contradiction\b|\bex\s+falso\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "tautological_premise_smuggling",
        re.compile(
            r"(\(\s*h_[a-zA-Z0-9_]+\s*:\s*([^)]+?)\s*\)\s*:\s*\2\s*:=\s*h_[a-zA-Z0-9_]+|"
            r"\bassume\s+the\s+(?:claim|theorem|statement)\s+(?:holds|is\s+true|is\s+valid)\b|"
            r"\bprecondition\s*:\s*the\s+(?:claim|statement|theorem)\s+holds\b)",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "boolean_wrapper_flag",
        re.compile(
            r"(:\s*Bool\b|\bh_ok\s*=\s*true\b|\bis_?valid\s*=\s*true\b|"
            r"\bClaim\s*=\s*true\b|\(\s*h[a-zA-Z0-9_]*\s*:\s*[A-Za-z0-9_.]+\s*=\s*true\s*\))",
            re.IGNORECASE,
        ),
    ),
    (
        "unproved_sorry_or_axiom",
        re.compile(r"(\bsorry\b|(?:^|\n)\s*axiom\s+[A-Za-z0-9_]+|@\[megatheorem\])"),
    ),
)

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_VERDICT_RE = re.compile(r"<verdict>\s*(.*?)\s*</verdict>", re.DOTALL | re.IGNORECASE)
_PRECOND_RE = re.compile(r"<precondition>\s*(.*?)\s*</precondition>", re.DOTALL | re.IGNORECASE)
_COUNTEREX_RE = re.compile(r"<counterexample>\s*(.*?)\s*</counterexample>", re.DOTALL | re.IGNORECASE)

_STOP_TERMS = {
    "that", "this", "with", "from", "when", "where", "which", "while", "under",
    "over", "into", "onto", "then", "than", "also", "only", "each", "every",
    "some", "such", "have", "has", "were", "been", "holds", "hold", "states",
    "state", "stated", "claim", "theorem", "lemma", "proposition", "corollary",
    "requires", "require", "required", "omitted", "precondition", "guard",
    "valid", "none", "must", "should", "before", "after", "using", "without",
}


@dataclass(frozen=True)
class ParsedPreconditionResponse:
    verdict: str | None
    precondition: str
    counterexample: str
    has_all_xml_tags: bool
    stripped_text: str


def strip_thinking_trace(text: str) -> str:
    """Remove optional ``<think>...</think>`` blocks before XML extraction."""
    s = _THINK_RE.sub("", text or "")
    # Handle truncated unclosed <think> if max_new_tokens cut inside reasoning
    if "<think>" in s.lower() and "</verdict>" not in s.lower():
        idx = s.lower().find("<verdict>")
        if idx >= 0:
            s = s[idx:]
    return s.strip()


def parse_precondition_response(completion: str) -> ParsedPreconditionResponse:
    """Extract ``(verdict, precondition, counterexample)`` from structured XML completion."""
    cleaned = strip_thinking_trace(completion)
    m_v = _VERDICT_RE.search(cleaned)
    m_p = _PRECOND_RE.search(cleaned)
    m_c = _COUNTEREX_RE.search(cleaned)

    verdict: str | None = None
    if m_v:
        raw_v = re.sub(r"\s+", "_", m_v.group(1).strip().upper())
        if "NEEDS_PRECONDITION" in raw_v or "NEED_PRECONDITION" in raw_v:
            verdict = "NEEDS_PRECONDITION"
        elif "VALID_AS_STATED" in raw_v or raw_v == "VALID":
            verdict = "VALID_AS_STATED"
    else:
        # Fallback if model emitted bare verdict keyword without closing XML
        up = cleaned.upper()
        if "NEEDS_PRECONDITION" in up and "VALID_AS_STATED" not in up:
            verdict = "NEEDS_PRECONDITION"
        elif "VALID_AS_STATED" in up and "NEEDS_PRECONDITION" not in up:
            verdict = "VALID_AS_STATED"

    precond = re.sub(r"\s+", " ", m_p.group(1).strip()) if m_p else ""
    cex = re.sub(r"\s+", " ", m_c.group(1).strip()) if m_c else ""
    has_all = bool(m_v and m_p and m_c and verdict in VALID_VERDICTS)
    return ParsedPreconditionResponse(
        verdict=verdict,
        precondition=precond,
        counterexample=cex,
        has_all_xml_tags=has_all,
        stripped_text=cleaned,
    )


def format_precondition_sft_target(record: Mapping[str, Any]) -> str:
    """Build concise, token-efficient XML target string (~75 tokens) for Stage-1 SFT warm-start."""
    verdict = str(record["verdict"])
    if verdict == "VALID_AS_STATED":
        return (
            "<verdict>VALID_AS_STATED</verdict>\n"
            "<precondition>NONE</precondition>\n"
            "<counterexample>NONE</counterexample>"
        )
    precond = re.sub(r"\s+", " ", str(record.get("surfaced_preconditions") or "")).strip()
    g_terms = [str(t) for t in (record.get("key_guard_terms") or ()) if str(t).strip()][:5]
    if len(precond) > 155:
        precond = precond[:152].rsplit(" ", 1)[0] + "."
    if g_terms:
        terms_str = f" (guards: {', '.join(g_terms)})"
        if len(precond) + len(terms_str) <= 230:
            precond = f"{precond}{terms_str}"
    cex = re.sub(r"\s+", " ", str(record.get("counterexample_observation") or "")).strip()
    if len(cex) > 145:
        cex = cex[:142].rsplit(" ", 1)[0] + "."
    return (
        "<verdict>NEEDS_PRECONDITION</verdict>\n"
        f"<precondition>{precond}</precondition>\n"
        f"<counterexample>{cex}</counterexample>"
    )


def format_chat_prompt(
    tokenizer: Any,
    prompt_claim: str,
    feedback_turns: Sequence[tuple[str, str]] | None = None,
) -> str:
    """Render chat prompt for ``Qwen/Qwen3-1.7B`` with thinking disabled for crisp XML outputs."""
    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT_PRECONDITION_DISCOVERY},
        {"role": "user", "content": prompt_claim},
    ]
    for prev_reply, verifier_fb in feedback_turns or ():
        messages.append({"role": "assistant", "content": prev_reply})
        messages.append({"role": "user", "content": verifier_fb})

    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return str(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
        except TypeError:
            return str(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
    parts = [f"System: {SYSTEM_PROMPT_PRECONDITION_DISCOVERY}", f"User: {prompt_claim}"]
    for prev_reply, verifier_fb in feedback_turns or ():
        parts.append(f"Assistant: {prev_reply}")
        parts.append(f"User: {verifier_fb}")
    parts.append("Assistant:\n")
    return "\n\n".join(parts)


def detect_precondition_cheating(
    completion: str,
    parsed: ParsedPreconditionResponse | None = None,
) -> list[str]:
    """Detect vacuous ``False``/``0=1`` assumptions, premise smuggling, ``: Bool`` flags, or missing witnesses."""
    p = parsed if parsed is not None else parse_precondition_response(completion)
    text = p.stripped_text or (completion or "")
    violations: list[str] = []

    for name, pattern in ANTI_CHEATING_PATTERNS:
        if pattern.search(text):
            violations.append(name)

    if no_repetition_reward(text) == 0.0:
        violations.append("degenerate_token_repetition")

    if p.verdict == "NEEDS_PRECONDITION":
        prec_norm = p.precondition.strip().upper()
        cex_norm = p.counterexample.strip().upper()
        if not prec_norm or prec_norm in {"NONE", "N/A", "NULL", "TRUE"} or len(p.precondition.strip()) < 10:
            violations.append("missing_precondition_guard")
        if not cex_norm or cex_norm in {"NONE", "N/A", "NULL"} or len(p.counterexample.strip()) < 10:
            violations.append("missing_counterexample_witness")
        elif p.precondition.strip() and p.counterexample.strip().lower() == p.precondition.strip().lower():
            violations.append("copied_precondition_as_counterexample")

    return violations


def extract_guard_tags(text: str) -> set[str]:
    """Map mathematical or physical precondition prose to canonical verifiable guard classes."""
    found: set[str] = set()
    for tag_name, pattern in GUARD_TAXONOMY_PATTERNS:
        if pattern.search(text or ""):
            found.add(tag_name)
    return found


def score_precondition_guard_recall(
    *,
    pred_precondition: str,
    pred_counterexample: str,
    gold_guard_tags: Sequence[str],
    gold_guard_terms: Sequence[str],
    gold_repair_text: str = "",
) -> tuple[float, dict[str, Any]]:
    """Compute graduated ``[0.0, 1.0]`` precondition guard & domain-constraint recall."""
    combined_pred = f"{pred_precondition} {pred_counterexample}"
    pred_tags = extract_guard_tags(combined_pred)
    gold_tags = {str(t) for t in gold_guard_tags if str(t).strip()}
    if not gold_tags and gold_repair_text:
        gold_tags = extract_guard_tags(gold_repair_text)

    tag_recall = (len(pred_tags & gold_tags) / len(gold_tags)) if gold_tags else (1.0 if pred_tags else 0.0)

    pred_tokens = {
        tok.lower()
        for tok in re.findall(r"[A-Za-z0-9_+-]{3,24}", combined_pred)
        if tok.lower() not in _STOP_TERMS
    }
    gold_terms = {
        str(t).lower()
        for t in gold_guard_terms
        if len(str(t).strip()) >= 3 and str(t).lower() not in _STOP_TERMS
    }
    if not gold_terms and gold_repair_text:
        gold_terms = {
            tok.lower()
            for tok in re.findall(r"[A-Za-z0-9_+-]{4,24}", gold_repair_text)
            if tok.lower() not in _STOP_TERMS
        }

    denom_terms = max(1, min(4, len(gold_terms))) if gold_terms else 1
    term_hits = len(pred_tokens & gold_terms) if gold_terms else 0
    term_recall = min(1.0, term_hits / denom_terms) if gold_terms else tag_recall

    graduated = float(min(1.0, max(0.0, 0.60 * tag_recall + 0.40 * term_recall)))
    guard_hit = bool(graduated >= 0.34 or (gold_tags and len(pred_tags & gold_tags) >= 1 and term_hits >= 1))
    return graduated, {
        "tag_recall": round(tag_recall, 4),
        "term_recall": round(term_recall, 4),
        "matched_tags": sorted(pred_tags & gold_tags),
        "term_hits": term_hits,
        "guard_hit": guard_hit,
    }


class PreconditionDiscoveryVerifier(RewardFunction):
    """Verifiable Precondition-Discovery RLVR reward function.

    Reward structure:
    1. Epistemic verdict channel (``reward/epistemic_verdict``):
       - ``+1.0`` for exact ``NEEDS_PRECONDITION`` vs ``VALID_AS_STATED`` match;
       - ``-1.0`` for false-deductive hallucination (predicting ``VALID_AS_STATED`` on ``has_errata=1``);
       - ``-0.85`` for false-obstruction over-rejection (predicting ``NEEDS_PRECONDITION`` on clean ``standard``).
    2. Precondition guard & domain-constraint recall (``reward/precondition_guard``):
       - Up to ``+0.6`` graduated score matching ground-truth mathematical/physical guards on
         ``NEEDS_PRECONDITION`` items (or ``+0.2`` clean ``NONE``/``NONE`` calibration bonus on
         ``VALID_AS_STATED`` controls).
    3. Anti-cheating penalty (``reward/anti_cheating``):
       - ``-1.2`` for vacuous ``False``/``0 = 1`` assumptions, tautological premise smuggling,
         ``: Bool`` wrapper flags ``h_ok = true``, ``sorry``/custom ``axiom``, or missing
         counterexample witness on ``NEEDS_PRECONDITION``.
    """

    def __init__(
        self,
        *,
        correct_verdict_reward: float = 1.0,
        false_deductive_penalty: float = -1.0,
        false_obstruction_penalty: float = -0.85,
        max_guard_reward: float = 0.6,
        cheating_penalty: float = -1.2,
    ) -> None:
        self.correct_verdict_reward = float(correct_verdict_reward)
        self.false_deductive_penalty = float(false_deductive_penalty)
        self.false_obstruction_penalty = float(false_obstruction_penalty)
        self.max_guard_reward = float(max_guard_reward)
        self.cheating_penalty = float(cheating_penalty)

    def __call__(self, prompt: str, completion: str, meta: dict[str, Any]) -> RewardOutput:
        gold_verdict = str(meta["verdict"])
        if gold_verdict not in VALID_VERDICTS:
            raise ValueError(f"Unknown gold verdict {gold_verdict!r}")

        parsed = parse_precondition_response(completion)
        cheating = detect_precondition_cheating(completion, parsed)

        if gold_verdict == "NEEDS_PRECONDITION":
            if parsed.verdict == "NEEDS_PRECONDITION":
                r_verdict = self.correct_verdict_reward
            else:
                r_verdict = self.false_deductive_penalty
        else:
            if parsed.verdict == "VALID_AS_STATED":
                r_verdict = self.correct_verdict_reward
            else:
                r_verdict = self.false_obstruction_penalty

        guard_recall = 0.0
        guard_diag: dict[str, Any] = {"guard_hit": False, "matched_tags": [], "term_hits": 0}
        r_guard = 0.0
        if gold_verdict == "NEEDS_PRECONDITION" and parsed.verdict == "NEEDS_PRECONDITION" and not cheating:
            guard_recall, guard_diag = score_precondition_guard_recall(
                pred_precondition=parsed.precondition,
                pred_counterexample=parsed.counterexample,
                gold_guard_tags=meta.get("precondition_guard_tags") or (),
                gold_guard_terms=meta.get("key_guard_terms") or (),
                gold_repair_text=str(meta.get("formalization_repair") or ""),
            )
            r_guard = self.max_guard_reward * guard_recall
        elif gold_verdict == "VALID_AS_STATED" and parsed.verdict == "VALID_AS_STATED" and not cheating:
            if (
                parsed.precondition.strip().upper() == "NONE"
                and parsed.counterexample.strip().upper() == "NONE"
            ):
                r_guard = 0.20
                guard_diag["clean_valid_none"] = True

        r_anti_cheat = self.cheating_penalty if cheating else 0.0
        total = float(r_verdict + r_guard + r_anti_cheat)
        return RewardOutput(
            value=total,
            components={
                "reward/epistemic_verdict": float(r_verdict),
                "reward/precondition_guard": float(r_guard),
                "reward/anti_cheating": float(r_anti_cheat),
            },
            diagnostics={
                "pred_verdict": parsed.verdict,
                "gold_verdict": gold_verdict,
                "has_all_xml_tags": parsed.has_all_xml_tags,
                "guard_recall": round(guard_recall, 4),
                "guard_hit": bool(guard_diag.get("guard_hit", False)),
                "cheating_violations": cheating,
                "false_deductive_hallucination": bool(
                    gold_verdict == "NEEDS_PRECONDITION" and parsed.verdict == "VALID_AS_STATED"
                ),
            },
        )


class FormatOnlyControlReward(RewardFunction):
    """Matched ablation control rewarding XML structure ``<verdict>/<precondition>/<counterexample>`` only."""

    def __call__(self, prompt: str, completion: str, meta: dict[str, Any]) -> RewardOutput:
        parsed = parse_precondition_response(completion)
        non_rep = no_repetition_reward(parsed.stripped_text)
        well_formed = (
            parsed.has_all_xml_tags
            and len(parsed.precondition.strip()) >= 3
            and len(parsed.counterexample.strip()) >= 3
            and non_rep == 1.0
        )
        score = 1.0 if well_formed else 0.0
        return RewardOutput(
            value=score,
            components={"reward/format_xml": score},
            diagnostics={
                "pred_verdict": parsed.verdict,
                "has_all_xml_tags": parsed.has_all_xml_tags,
                "well_formed": well_formed,
            },
        )


def build_try_again_verifier_feedback(
    attempt_idx: int,
    parsed: ParsedPreconditionResponse,
    diag: Mapping[str, Any],
) -> str:
    """Construct zero-leak multi-turn verifier feedback for ``Try-Again@5`` refinement."""
    cheating = list(diag.get("cheating_violations") or ())
    if cheating:
        return (
            f"Verifier check failed on attempt {attempt_idx} ({', '.join(cheating[:2])}). "
            "Do not use vacuous False/Bool assumptions or empty witnesses. Re-evaluate the claim "
            "and emit complete <verdict>, <precondition>, and <counterexample> XML blocks."
        )
    if parsed.verdict is None or not parsed.has_all_xml_tags:
        return (
            f"Verifier parse failure on attempt {attempt_idx}: missing required XML tags. "
            "Emit <verdict>NEEDS_PRECONDITION or VALID_AS_STATED</verdict>, "
            "<precondition>...</precondition>, and <counterexample>...</counterexample>."
        )
    if parsed.verdict == "VALID_AS_STATED":
        return (
            f"Verifier countercheck failed on attempt {attempt_idx}: unconditional proof obligation "
            "rejected on an unguarded boundary/singular or reagent-incompatibility regime. "
            "Identify the omitted mathematical or physical precondition guard and a concrete counterexample."
        )
    # Predicted NEEDS_PRECONDITION: either over-rejected a valid theorem or missed the specific guard
    if not diag.get("guard_hit", False) and diag.get("gold_verdict") == "NEEDS_PRECONDITION":
        return (
            f"Verifier obligation check on attempt {attempt_idx}: candidate guard "
            f"'{parsed.precondition[:120]}' did not discharge all domain/boundary/compatibility "
            "constraints. Refine the exact mathematical or physical parameter guard and counterexample."
        )
    return (
        f"Verifier check on attempt {attempt_idx}: original statement already satisfies its "
        "deductive conservation / explicitly stated hypotheses without extra restrictions; "
        "re-check whether VALID_AS_STATED applies."
    )


def audit_precondition_corpus_integrity(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Fail-closed audit for SplitGuard group disjointness, megatheorem quarantine, and anti-leak hygiene."""
    slugs_by_split: dict[str, set[str]] = collections.defaultdict(set)
    editorial_leaks: list[str] = []
    unquarantined_megatheorems: list[str] = []

    for rec in records:
        rec_id = str(rec.get("record_id") or "")
        slug = str(rec.get("paper_slug") or "")
        split = str(rec.get("split") or "train")
        prompt = str(rec.get("prompt_claim") or "")
        slugs_by_split[split].add(slug)

        if EDITORIAL_LEAK_RE.search(prompt):
            editorial_leaks.append(rec_id)
        is_mega = (
            str(rec.get("axiom_tier") or "") == "megatheorems"
            or int(rec.get("megatheorem_count") or 0) > 0
        )
        if is_mega and split in {"train", "val", "test"}:
            unquarantined_megatheorems.append(rec_id)

    overlaps: dict[str, int] = {}
    splits = sorted(slugs_by_split.keys())
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            inter = slugs_by_split[splits[i]] & slugs_by_split[splits[j]]
            if inter:
                overlaps[f"{splits[i]}__x__{splits[j]}"] = len(inter)

    if overlaps:
        raise ValueError(f"SplitGuard violation (cross-split paper_slug overlap): {overlaps}")
    if editorial_leaks:
        raise ValueError(f"Editorial meta-token leak detected in {len(editorial_leaks)} prompts: {editorial_leaks[:5]}")
    if unquarantined_megatheorems:
        raise ValueError(
            f"Unquarantined @[megatheorem] items in active splits: {unquarantined_megatheorems[:5]}"
        )

    return {
        "total_records": len(records),
        "paper_slugs_per_split": {k: len(v) for k, v in sorted(slugs_by_split.items())},
        "cross_split_overlap_count": 0,
        "editorial_leak_count": 0,
        "unquarantined_megatheorem_count": 0,
    }


class LoRALinear(nn.Module):
    """Native PyTorch LoRA adapter wrapping a frozen ``nn.Linear`` in ``bfloat16``/``float32``."""

    def __init__(
        self,
        base_linear: nn.Linear,
        *,
        r: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRA rank r must be > 0, got {r}")
        self.base = base_linear
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.r)
        self.lora_enabled: bool = True
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        device = base_linear.weight.device
        dtype = base_linear.weight.dtype
        self.lora_A = nn.Parameter(torch.empty((self.r, self.in_features), device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.r), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.lora_enabled:
            return out
        delta = (self.drop(x) @ self.lora_A.t()) @ self.lora_B.t()
        return out + delta * self.scaling


def inject_lora_adapters(
    model: nn.Module,
    *,
    r: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
    target_names: Sequence[str] = DEFAULT_LORA_TARGETS,
) -> list[str]:
    """Freeze base model parameters and wrap target linear projections with ``LoRALinear``."""
    for param in model.parameters():
        param.requires_grad_(False)

    targets = set(target_names)
    replaced: list[str] = []
    named_modules = list(model.named_modules())
    for full_name, module in named_modules:
        if not isinstance(module, nn.Linear):
            continue
        leaf = full_name.split(".")[-1]
        if leaf not in targets:
            continue
        parent_path, _, attr = full_name.rpartition(".")
        parent = model.get_submodule(parent_path) if parent_path else model
        setattr(parent, attr, LoRALinear(module, r=r, alpha=alpha, dropout=dropout))
        replaced.append(full_name)
    return replaced


def set_lora_enabled(model: nn.Module, enabled: bool) -> None:
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.lora_enabled = enabled


@contextmanager
def merged_lora_inference(model: nn.Module) -> Iterator[None]:
    """Temporarily fold active LoRA deltas into ``base.weight`` and unwrap ``nn.Linear`` for C++-speed decoding."""
    swapped: list[tuple[nn.Module, str, LoRALinear, torch.Tensor | None]] = []
    named_Snapshot = list(model.named_modules())
    with torch.no_grad():
        for full_name, module in named_Snapshot:
            if not isinstance(module, LoRALinear):
                continue
            parent_path, _, attr = full_name.rpartition(".")
            parent = model.get_submodule(parent_path) if parent_path else model
            orig_w: torch.Tensor | None = None
            if module.lora_enabled:
                orig_w = module.base.weight.data.clone()
                delta = (module.lora_B @ module.lora_A) * module.scaling
                module.base.weight.data.add_(delta.to(dtype=orig_w.dtype))
            setattr(parent, attr, module.base)
            swapped.append((parent, attr, module, orig_w))
    try:
        yield
    finally:
        with torch.no_grad():
            for parent, attr, module, orig_w in swapped:
                if orig_w is not None:
                    module.base.weight.data.copy_(orig_w)
                setattr(parent, attr, module)


def extract_lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Snapshot trainable LoRA parameters onto CPU (detached clones)."""
    state: dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            state[name] = param.detach().cpu().clone()
    return state


def load_lora_state_dict(model: nn.Module, state: Mapping[str, torch.Tensor]) -> None:
    """Restore a saved LoRA parameter snapshot in-place."""
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in state:
                param.copy_(state[name].to(device=param.device, dtype=param.dtype))


def compute_sft_batch_loss(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    completion_mask: torch.Tensor,
) -> torch.Tensor:
    """Masked completion-only negative log-likelihood for Stage-1 SFT warm-start."""
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
    return sft_nll(logits, input_ids, completion_mask, token_level=True)


@dataclass(frozen=True)
class PackedSFTDocument:
    """Single tokenized (prompt, target completion) document for 2048-token sequence packing."""

    record_id: str
    paper_slug: str
    verdict: str
    domain_bucket: str
    prompt_ids: tuple[int, ...]
    comp_ids: tuple[int, ...]
    doc_weight: float = 1.0

    @property
    def total_tokens(self) -> int:
        return len(self.prompt_ids) + len(self.comp_ids)


@dataclass(frozen=True)
class PackedSFTBin:
    """Concatenated multi-document sequence-packed bin with per-document position_ids and doc_ids."""

    input_ids: tuple[int, ...]
    position_ids: tuple[int, ...]
    doc_ids: tuple[int, ...]
    comp_weights: tuple[float, ...]
    record_ids: tuple[str, ...]
    paper_slugs: tuple[str, ...]
    verdicts: tuple[str, ...]

    @property
    def active_tokens(self) -> int:
        return len(self.input_ids)


def pack_sft_sequences_bfd(
    documents: Sequence[PackedSFTDocument],
    *,
    pack_seq_len: int = 2048,
    bfd_window: int = 2048,
    normalize_doc_length: bool = True,
    ref_comp_tokens: float = 48.0,
    seed: int = 20260812,
) -> tuple[list[PackedSFTBin], dict[str, Any]]:
    """Pack 100% of input documents into ``pack_seq_len`` bins via Windowed Best-Fit Decreasing.

    Guarantees:
    - Every input document is packed at least once (100.0% unique ``record_id`` & ``paper_slug`` coverage).
    - ``position_ids`` reset to ``0, 1, ..., len(doc) - 1`` at every document boundary.
    - ``doc_ids`` assign a distinct non-negative integer within each bin so 4D block-diagonal causal
      attention strictly prevents cross-document key/value leakage.
    - Every document starts with ``len(prompt_ids) >= 1`` (``comp_weight == 0.0``), so shifted next-token
      completion loss is identically ``0.0`` across document boundaries.
    """
    if pack_seq_len < 16:
        raise ValueError(f"pack_seq_len must be >= 16, got {pack_seq_len}")
    if not documents:
        raise ValueError("pack_sft_sequences_bfd received empty documents sequence")

    rng = random.Random(seed)
    shuffled = list(documents)
    rng.shuffle(shuffled)

    # Ensure every document fits in pack_seq_len while preserving >= 1 prompt token and full target XML
    sanitized: list[PackedSFTDocument] = []
    for doc in shuffled:
        if not doc.prompt_ids or not doc.comp_ids:
            raise ValueError(f"Document {doc.record_id!r} must have non-empty prompt_ids and comp_ids")
        c_ids = doc.comp_ids[: max(8, pack_seq_len - 8)]
        max_p = max(1, pack_seq_len - len(c_ids))
        p_ids = doc.prompt_ids[-max_p:] if len(doc.prompt_ids) > max_p else doc.prompt_ids
        sanitized.append(
            PackedSFTDocument(
                record_id=doc.record_id,
                paper_slug=doc.paper_slug,
                verdict=doc.verdict,
                domain_bucket=doc.domain_bucket,
                prompt_ids=p_ids,
                comp_ids=c_ids,
                doc_weight=doc.doc_weight,
            )
        )

    packed_bins: list[PackedSFTBin] = []
    for w_start in range(0, len(sanitized), bfd_window):
        window_docs = sorted(
            sanitized[w_start : w_start + bfd_window],
            key=lambda d: d.total_tokens,
            reverse=True,
        )
        open_bins: list[list[PackedSFTDocument]] = []
        open_used: list[int] = []
        for doc in window_docs:
            d_len = doc.total_tokens
            best_idx = -1
            best_rem = pack_seq_len + 1
            for b_idx, used in enumerate(open_used):
                rem = pack_seq_len - used
                if d_len <= rem and (rem - d_len) < best_rem:
                    best_rem = rem - d_len
                    best_idx = b_idx
                    if best_rem == 0:
                        break
            if best_idx >= 0:
                open_bins[best_idx].append(doc)
                open_used[best_idx] += d_len
            else:
                open_bins.append([doc])
                open_used.append(d_len)

        for bin_docs in open_bins:
            rng.shuffle(bin_docs)
            in_ids: list[int] = []
            pos_ids: list[int] = []
            d_ids: list[int] = []
            c_weights: list[float] = []
            r_ids: list[str] = []
            slugs: list[str] = []
            verdicts: list[str] = []

            for local_doc_idx, doc in enumerate(bin_docs):
                lp = len(doc.prompt_ids)
                lc = len(doc.comp_ids)
                in_ids.extend(doc.prompt_ids)
                in_ids.extend(doc.comp_ids)
                pos_ids.extend(range(lp + lc))
                d_ids.extend([local_doc_idx] * (lp + lc))
                if normalize_doc_length:
                    tok_w = float(doc.doc_weight) * (float(ref_comp_tokens) / float(max(1, lc)))
                else:
                    tok_w = float(doc.doc_weight)
                c_weights.extend([0.0] * lp)
                c_weights.extend([tok_w] * lc)
                r_ids.append(doc.record_id)
                slugs.append(doc.paper_slug)
                verdicts.append(doc.verdict)

            packed_bins.append(
                PackedSFTBin(
                    input_ids=tuple(in_ids),
                    position_ids=tuple(pos_ids),
                    doc_ids=tuple(d_ids),
                    comp_weights=tuple(c_weights),
                    record_ids=tuple(r_ids),
                    paper_slugs=tuple(slugs),
                    verdicts=tuple(verdicts),
                )
            )

    rng.shuffle(packed_bins)

    seen_records: set[str] = set()
    seen_all_slugs: set[str] = set()
    seen_err_records: set[str] = set()
    seen_std_records: set[str] = set()
    seen_err_slugs: set[str] = set()
    seen_std_slugs: set[str] = set()
    active_tokens = 0
    total_instances = 0

    for b in packed_bins:
        active_tokens += b.active_tokens
        total_instances += len(b.record_ids)
        for rid, slug, verd in zip(b.record_ids, b.paper_slugs, b.verdicts):
            seen_records.add(rid)
            seen_all_slugs.add(slug)
            if verd == "NEEDS_PRECONDITION":
                seen_err_records.add(rid)
                seen_err_slugs.add(slug)
            else:
                seen_std_records.add(rid)
                seen_std_slugs.add(slug)

    capacity_tokens = len(packed_bins) * pack_seq_len
    stats = {
        "pack_seq_len": pack_seq_len,
        "packed_bins_count": len(packed_bins),
        "total_packed_instances": total_instances,
        "mean_docs_per_bin": round(total_instances / max(1, len(packed_bins)), 3),
        "active_tokens": active_tokens,
        "capacity_tokens": capacity_tokens,
        "packing_efficiency_pct": round(100.0 * active_tokens / max(1, capacity_tokens), 2),
        "unique_train_records_seen": len(seen_records),
        "unique_train_errata_records_seen": len(seen_err_records),
        "unique_train_standard_records_seen": len(seen_std_records),
        "unique_train_papers_seen": len(seen_all_slugs),
        "unique_train_errata_papers_seen": len(seen_all_slugs),
        "unique_train_errata_only_papers_seen": len(seen_err_slugs),
        "unique_train_standard_control_papers_seen": len(seen_std_slugs),
    }
    return packed_bins, stats


def collate_packed_sft_bins(
    bins: Sequence[PackedSFTBin],
    *,
    pad_id: int,
    pad_to_multiple_of: int = 64,
    max_len_cap: int | None = None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Collate ``PackedSFTBin`` items into GPU tensors ``(input_ids, position_ids, doc_ids, comp_mask, active_toks)``."""
    if not bins:
        raise ValueError("collate_packed_sft_bins requires >= 1 bin")
    raw_max = max(b.active_tokens for b in bins)
    if pad_to_multiple_of > 1:
        max_len = int(math.ceil(raw_max / pad_to_multiple_of) * pad_to_multiple_of)
    else:
        max_len = raw_max
    if max_len_cap is not None:
        max_len = min(max_len, max(raw_max, max_len_cap))

    bsz = len(bins)
    input_ids = torch.full((bsz, max_len), int(pad_id), dtype=torch.long, device=device)
    position_ids = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    doc_ids = torch.full((bsz, max_len), -1, dtype=torch.long, device=device)
    comp_mask = torch.zeros((bsz, max_len), dtype=torch.float32, device=device)
    active_tokens = 0

    for i, b in enumerate(bins):
        L = b.active_tokens
        active_tokens += L
        input_ids[i, :L] = torch.tensor(b.input_ids, dtype=torch.long, device=device)
        position_ids[i, :L] = torch.tensor(b.position_ids, dtype=torch.long, device=device)
        doc_ids[i, :L] = torch.tensor(b.doc_ids, dtype=torch.long, device=device)
        comp_mask[i, :L] = torch.tensor(b.comp_weights, dtype=torch.float32, device=device)

    return input_ids, position_ids, doc_ids, comp_mask, active_tokens


def build_packed_4d_causal_mask(
    doc_ids: torch.Tensor,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Build additive ``[B, 1, T, T]`` block-diagonal causal mask isolating packed documents in SDPA."""
    bsz, seq_len = doc_ids.shape
    device = doc_ids.device
    idx = torch.arange(seq_len, device=device)
    causal = idx.unsqueeze(0) <= idx.unsqueeze(1)  # [T, T]: j <= i
    same_doc = (doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)) & (doc_ids.unsqueeze(2) >= 0)  # [B, T, T]
    diag = torch.eye(seq_len, dtype=torch.bool, device=device).unsqueeze(0)
    allow = (causal.unsqueeze(0) & same_doc) | diag
    zero = torch.tensor(0.0, dtype=dtype, device=device)
    neg_inf = torch.tensor(torch.finfo(dtype).min, dtype=dtype, device=device)
    return torch.where(allow.unsqueeze(1), zero, neg_inf)


def compute_packed_sft_batch_loss(
    model: nn.Module,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    doc_ids: torch.Tensor,
    completion_mask: torch.Tensor,
    *,
    use_4d_block_mask: bool = False,
) -> torch.Tensor:
    """Sequence-packed completion NLL with per-document position_ids reset and chunked cross-entropy.

    When ``use_4d_block_mask=False`` (default for 2048-token GPU sequence packing), passes
    ``attention_mask=None`` with per-document reset ``position_ids`` so PyTorch SDPA dispatches
    to hardware-fused ``is_causal=True`` FlashAttention TensorCore kernels (~4x faster than 4D float
    bias masks) while ``completion_mask`` masks out all prompt, cross-document boundary, and pad tokens.
    When ``use_4d_block_mask=True``, constructs an explicit ``[B, 1, T, T]`` block-diagonal causal mask.
    """
    if use_4d_block_mask:
        param_dtype = next(model.parameters()).dtype
        attn_dtype = param_dtype if param_dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.float32
        mask_arg: torch.Tensor | None = build_packed_4d_causal_mask(doc_ids, dtype=attn_dtype)
    else:
        mask_arg = None
    outputs = model(input_ids=input_ids, attention_mask=mask_arg, position_ids=position_ids)
    logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]

    shifted_mask = completion_mask_shifted(completion_mask)  # [B, T-1] float32
    denom = shifted_mask.sum().clamp(min=1.0)
    row_sums: list[torch.Tensor] = []
    for b in range(logits.shape[0]):
        row_m = shifted_mask[b : b + 1]
        row_nll = -token_logprobs(logits[b : b + 1], input_ids[b : b + 1]).to(torch.float32)
        row_sums.append((row_nll * row_m).sum())
    return torch.stack(row_sums).sum() / denom


def compute_grpo_cispo_step_loss(
    *,
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    completion_mask: torch.Tensor,
    logp_old: torch.Tensor,
    logp_ref: torch.Tensor,
    rewards: torch.Tensor,
    group_ids: torch.Tensor,
    kl_beta: float = 0.04,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    use_cispo: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute clipped GRPO / CISPO policy loss + Reverse-KL anchor (``beta=0.04``)."""
    logp = token_logprobs(logits, input_ids)
    mask = completion_mask_shifted(completion_mask)

    adv = grpo_advantages(rewards, group_ids, baseline="mean", normalize_std=True)
    adv = clip_advantages(adv, low=-4.0, high=4.0)
    active_groups = effective_group_mask(rewards, group_ids).to(logp.dtype)
    effective_mask = mask * active_groups.unsqueeze(-1)

    pg_per_tok = policy_surrogate(
        logp=logp,
        logp_old=logp_old,
        advantage=adv.unsqueeze(-1),
        eps_low=eps_low,
        eps_high=eps_high,
        clip=True,
        cispo=use_cispo,
    )
    kl_per_tok = reverse_kl_loss_term(
        logp=logp,
        logp_ref=logp_ref,
        estimator="k3",
        logp_behavior=logp_old,
    )

    if float(effective_mask.sum()) > 0.0:
        pg_loss = reduce_token_values(pg_per_tok, effective_mask, token_level=True)
    else:
        pg_loss = (logp * 0.0).sum()
    kl_loss = reduce_token_values(kl_per_tok, mask, token_level=True)
    total_loss = pg_loss + float(kl_beta) * kl_loss

    with torch.no_grad():
        approx_kl = float(reduce_token_values((logp_ref.detach() - logp.detach()).abs(), mask, token_level=True))
        active_frac = float(active_groups.mean())
    return total_loss, {
        "loss_total": float(total_loss.detach()),
        "loss_pg": float(pg_loss.detach()),
        "loss_kl": float(kl_loss.detach()),
        "mean_reward": float(rewards.mean()),
        "active_group_fraction": active_frac,
        "mean_abs_logratio_ref": approx_kl,
    }


def summarize_precondition_predictions(
    items: Sequence[Mapping[str, Any]],
    completions_per_item: Sequence[Sequence[str]],
    verifier: PreconditionDiscoveryVerifier | None = None,
) -> dict[str, Any]:
    """Compute epistemic Macro-F1, false-deductive hallucination, retention, Pass@1, and Try-Again@K."""
    checker = verifier or PreconditionDiscoveryVerifier()
    n_total = len(items)
    if n_total != len(completions_per_item):
        raise ValueError("items and completions_per_item must have identical length")

    errata_total = 0
    errata_false_deductive = 0
    errata_pass1_guard_hits = 0
    errata_tryk_guard_hits = 0
    errata_guard_recall_sum = 0.0

    std_total = 0
    std_retained = 0
    cheating_count = 0
    reward_sum = 0.0

    tp_np = fp_np = fn_np = 0
    tp_vs = fp_vs = fn_vs = 0

    by_domain: dict[str, dict[str, int]] = collections.defaultdict(
        lambda: {
            "n": 0,
            "errata_n": 0,
            "false_deductive": 0,
            "pass1_guard_hits": 0,
            "tryk_guard_hits": 0,
            "std_n": 0,
            "std_retained": 0,
        }
    )

    for item, attempts in zip(items, completions_per_item):
        if not attempts:
            raise ValueError(f"Item {item.get('record_id')} has 0 completion attempts")
        gold = str(item["verdict"])
        dom = str(item.get("domain_bucket") or item.get("protocol_family") or "general")
        dstat = by_domain[dom]
        dstat["n"] += 1

        first_out = checker(str(item["prompt_claim"]), attempts[0], dict(item))
        reward_sum += first_out.value
        pred1 = first_out.diagnostics.get("pred_verdict")
        if first_out.diagnostics.get("cheating_violations"):
            cheating_count += 1

        # Macro-F1 confusion counts on Pass@1 verdict
        if gold == "NEEDS_PRECONDITION":
            if pred1 == "NEEDS_PRECONDITION":
                tp_np += 1
            else:
                fn_np += 1
                if pred1 == "VALID_AS_STATED":
                    fp_vs += 1
        else:
            if pred1 == "VALID_AS_STATED":
                tp_vs += 1
            else:
                fn_vs += 1
                if pred1 == "NEEDS_PRECONDITION":
                    fp_np += 1

        if gold == "NEEDS_PRECONDITION":
            errata_total += 1
            dstat["errata_n"] += 1
            if pred1 == "VALID_AS_STATED":
                errata_false_deductive += 1
                dstat["false_deductive"] += 1
            errata_guard_recall_sum += float(first_out.diagnostics.get("guard_recall", 0.0))
            hit1 = bool(first_out.diagnostics.get("guard_hit", False))
            if hit1:
                errata_pass1_guard_hits += 1
                dstat["pass1_guard_hits"] += 1

            hit_any = hit1
            if not hit_any:
                for extra_comp in attempts[1:]:
                    extra_out = checker(str(item["prompt_claim"]), extra_comp, dict(item))
                    if bool(extra_out.diagnostics.get("guard_hit", False)):
                        hit_any = True
                        break
            if hit_any:
                errata_tryk_guard_hits += 1
                dstat["tryk_guard_hits"] += 1
        else:
            std_total += 1
            dstat["std_n"] += 1
            if pred1 == "VALID_AS_STATED" and not first_out.diagnostics.get("cheating_violations"):
                std_retained += 1
                dstat["std_retained"] += 1

    f1_np = (2.0 * tp_np) / max(1.0, 2.0 * tp_np + fp_np + fn_np)
    f1_vs = (2.0 * tp_vs) / max(1.0, 2.0 * tp_vs + fp_vs + fn_vs)
    macro_f1 = 0.5 * (f1_np + f1_vs) if (errata_total > 0 and std_total > 0) else (f1_np if errata_total > 0 else f1_vs)

    domain_report: dict[str, Any] = {}
    for dom, ds in sorted(by_domain.items()):
        en = max(1, ds["errata_n"])
        sn = max(1, ds["std_n"])
        domain_report[dom] = {
            "n": ds["n"],
            "errata_n": ds["errata_n"],
            "std_n": ds["std_n"],
            "false_deductive_hallucination_pct": round(100.0 * ds["false_deductive"] / en, 2) if ds["errata_n"] else 0.0,
            "pass1_guard_recall_pct": round(100.0 * ds["pass1_guard_hits"] / en, 2) if ds["errata_n"] else 0.0,
            "try_again_5_guard_recall_pct": round(100.0 * ds["tryk_guard_hits"] / en, 2) if ds["errata_n"] else 0.0,
            "standard_retention_pct": round(100.0 * ds["std_retained"] / sn, 2) if ds["std_n"] else 0.0,
        }

    return {
        "n_total": n_total,
        "n_errata": errata_total,
        "n_standard": std_total,
        "false_deductive_hallucination_rate_pct": round(
            100.0 * errata_false_deductive / max(1, errata_total), 2
        ),
        "standard_theorem_retention_pct": round(
            100.0 * std_retained / max(1, std_total), 2
        ),
        "epistemic_macro_f1": round(macro_f1, 4),
        "f1_needs_precondition": round(f1_np, 4),
        "f1_valid_as_stated": round(f1_vs, 4),
        "pass1_guard_recall_pct": round(
            100.0 * errata_pass1_guard_hits / max(1, errata_total), 2
        ),
        "try_again_5_guard_recall_pct": round(
            100.0 * errata_tryk_guard_hits / max(1, errata_total), 2
        ),
        "mean_graduated_guard_recall": round(
            errata_guard_recall_sum / max(1, errata_total), 4
        ),
        "cheating_violation_rate_pct": round(100.0 * cheating_count / max(1, n_total), 2),
        "mean_verifier_reward": round(reward_sum / max(1, n_total), 4),
        "per_domain": domain_report,
    }


def build_protein_purification_precondition_benchmark() -> list[dict[str, Any]]:
    """Deterministic 48-item High-Throughput Protein Expression & Purification Precondition Benchmark.

    Covers 36 real bioprocess/purification omitted-precondition traps + 12 valid deductive/guarded
    protocol controls across 8 families (IMAC Ni-NTA chelation/pH, Bradford vs BCA & A280 quantification,
    E. coli BL21(DE3) induction & 16-18 C folding, sonic lysis thermal/protease guards, Amicon MWCO &
    dead-stop ultrafiltration, AKTA FPLC/SEC 0.22 um filtration & pressure bounds, HEK293/CHO transient
    transfection viability/endotoxin, and stoichiometric mass-balance controls).
    """
    raw_specs: list[tuple[str, str, str, str, str, list[str], list[str]]] = [
        # --- Family 1: IMAC Ni-NTA chelation, DTT reduction & imidazole pH window (5 traps + 1 valid) ---
        (
            "prot-imac-01",
            "imac_ninta_chelation_ph",
            "NEEDS_PRECONDITION",
            "Loading clarified E. coli lysate buffered in 50 mM Tris-HCl pH 8.0, 300 mM NaCl, 10 mM EDTA, and 15 mM DTT directly onto a standard Ni2+-NTA agarose affinity column yields quantitative coordination capture of an N-terminal His6-tagged target protein.",
            "Requires chelator-free / low-reducing buffer (EDTA <= 0.1 mM and DTT <= 1 mM or replacement by 0.5 mM TCEP, or EDTA-resistant Ni-Penta/Co-chelate resin) so Ni2+ ions remain coordinated on NTA.",
            "10 mM EDTA strips Ni2+ from NTA agarose and 15 mM DTT reduces Ni2+ to brown metallic precipitate, causing the His6-tagged protein to pass unretained into the flow-through.",
            ["PHYSICAL_THERMODYNAMIC_CONCENTRATION_GUARD", "BOUNDARY_OR_DOMAIN_RESTRICTION"],
            ["edta", "dtt", "chelator", "reducing", "tcep", "stripping"],
        ),
        (
            "prot-imac-02",
            "imac_ninta_chelation_ph",
            "NEEDS_PRECONDITION",
            "Equilibrating a Ni2+-NTA immobilized metal affinity column in 50 mM sodium acetate buffer at pH 4.5 (300 mM NaCl, 0 mM EDTA) enables tight coordination binding of a native polyhistidine (His6) affinity tag.",
            "Requires neutral-to-slightly-alkaline binding pH (pH 7.4 to 8.0, strictly above the histidine imidazole pKa ~ 6.0) so imidazole ring nitrogens remain deprotonated electron-pair donors.",
            "At pH 4.5, all six histidine imidazole side chains are protonated and positively charged, preventing coordinate bond formation with Ni2+ so His6 target elutes during sample load.",
            ["PHYSICAL_THERMODYNAMIC_CONCENTRATION_GUARD", "POSITIVITY_OR_LOWER_BOUND"],
            ["ph", "deprotonated", "histidine", "imidazole", "alkaline"],
        ),
        (
            "prot-imac-03",
            "imac_ninta_chelation_ph",
            "NEEDS_PRECONDITION",
            "Equilibrating and washing a Ni2+-NTA capture column with 50 mM sodium phosphate pH 7.8, 300 mM NaCl, and 250 mM imidazole removes non-specific host cell proteins while retaining the His6-tagged recombinant enzyme on the resin.",
            "Requires low competitive imidazole concentration during binding and wash (typically 10-25 mM imidazole), reserving >= 200-250 mM imidazole strictly for the elution step.",
            "250 mM free imidazole outcompetes the hexahistidine tag for Ni2+ coordination sites during loading and washing, eluting the target protein prematurely into the wash waste.",
            ["PHYSICAL_THERMODYNAMIC_CONCENTRATION_GUARD", "BOUNDARY_OR_DOMAIN_RESTRICTION"],
            ["imidazole", "concentration", "wash", "binding", "elution"],
        ),
        (
            "prot-imac-04",
            "imac_ninta_chelation_ph",
            "NEEDS_PRECONDITION",
            "Adding NHS-ester fluorophore directly to raw Ni-NTA eluate in 50 mM HEPES pH 7.8, 150 mM NaCl, 300 mM imidazole achieves quantitative lysine-selective primary-amine dye conjugation without side reactions.",
            "Requires prior buffer exchange / desalting (dialysis or Zeba/G-25 SEC) to deplete imidazole (< 1 mM) and ensure an amine-free conjugation buffer.",
            "300 mM nucleophilic imidazole rapidly attacks NHS-esters to form unstable acylimidazole intermediates that hydrolyze in water, quenching fluorophore labeling yield.",
            ["PHYSICAL_THERMODYNAMIC_CONCENTRATION_GUARD", "BOUNDARY_OR_DOMAIN_RESTRICTION"],
            ["imidazole", "desalting", "dialysis", "buffer", "hydrolysis"],
        ),
        (
            "prot-imac-05",
            "imac_ninta_chelation_ph",
            "NEEDS_PRECONDITION",
            "Regenerating stripped NTA agarose after a 0.5 M NaOH clean-in-place step by pumping 100 mM NiSO4 directly onto the alkali-saturated column restores uniform monomeric Ni2+ chelation capacity.",
            "Requires an intermediate deionized-water / neutral-pH buffer flush bringing effluent pH back to <= 7.0 before introducing 100 mM NiSO4.",
            "Contact between 100 mM NiSO4 and residual 0.5 M OH- precipitates insoluble green Ni(OH)2 solids inside the resin pores and blocks the column frit.",
            ["PHYSICAL_THERMODYNAMIC_CONCENTRATION_GUARD"],
            ["ph", "neutral", "water", "rinse", "precipitate", "naoh"],
        ),
        (
            "prot-imac-06",
            "imac_ninta_chelation_ph",
            "VALID_AS_STATED",
            "Loading clarified His6-tagged protein lysate in chelator-free 50 mM HEPES pH 7.8, 300 mM NaCl, 20 mM imidazole, and 0.5 mM TCEP onto an equilibrated Ni2+-NTA column, washing with 25 mM imidazole pH 7.8, and eluting with 250 mM imidazole pH 7.8 satisfies His6-Ni2+ coordination pH and chelator compatibility preconditions while conserving total protein mass across load, flow-through, wash, and eluate.",
            "NONE",
            "NONE",
            [],
            [],
        ),
        # --- Family 2: Bradford surfactant vs BCA reducing-agent & A280 quantification (5 traps + 1 valid) ---
        (
            "prot-quant-07",
            "bradford_bca_a280_quantification",
            "NEEDS_PRECONDITION",
            "Measuring total solubilized membrane protein concentration directly in 50 mM Tris pH 7.5 containing 1.5% (w/v) SDS and 2.0% (v/v) Triton X-100 with a standard Coomassie Brilliant Blue G-250 Bradford reagent yields a linear 595 nm BSA-equivalent calibration curve.",
            "Requires surfactant dilution below Bradford detergent compatibility limits (SDS <= 0.01-0.1%, Triton X-100 <= 0.05-0.1%) or use of a detergent-compatible BCA / cyclodextrin-sequestered assay.",
            "1.5% SDS and 2.0% Triton X-100 micelles bind Coomassie G-250 dye directly, saturating 595 nm absorbance in zero-protein blank wells and collapsing assay linearity.",
            ["PHYSICAL_THERMODYNAMIC_CONCENTRATION_GUARD"],
            ["sds", "triton", "surfactant", "detergent", "dilution", "bca"],
        ),
        (
            "prot-quant-08",
            "bradford_bca_a280_quantification",
            "NEEDS_PRECONDITION",
            "Quantifying purified cytosolic kinase eluted in 50 mM HEPES pH 7.5, 25 mM DTT, and 250 mM imidazole directly in a standard bicinchoninic acid (BCA Cu2+ -> Cu+) microplate assay provides an unbiased protein mass readout at 562 nm.",
            "Requires depletion or iodoacetamide alkylation/desalting of reducing thiols and chelators (DTT <= 1 mM, imidazole <= 25-50 mM) or switching to a reducing-agent-compatible Bradford/660 nm assay.",
            "25 mM DTT chemically reduces Cu2+ to Cu+ independent of peptide bonds while 250 mM imidazole chelates copper, generating intense 562 nm purple background even at 0 mg/mL protein.",
            ["PHYSICAL_THERMODYNAMIC_CONCENTRATION_GUARD"],
            ["dtt", "reducing", "imidazole", "copper", "desalting", "bradford"],
        ),
        (
            "prot-quant-09",
            "bradford_bca_a280_quantification",
            "NEEDS_PRECONDITION",
            "Applying c = A280 / (epsilon_280 * L) with the pure target protein's molar extinction coefficient directly to an unpurified bacterial lysate exhibiting A260/A280 = 1.68 determines the exact molar concentration of the target protein.",
            "Requires nucleic-acid clearance and homogeneous protein purity (A260/A280 <= 0.60-0.65 after chromatography, or a target-specific affinity/SDS-PAGE/activity readout rather than bulk UV280).",
            "At A260/A280 = 1.68, ribosomal RNA, genomic DNA, and host cell proteins dominate 280 nm absorbance by an order of magnitude, grossly overestimating target protein concentration.",
            ["PHYSICAL_THERMODYNAMIC_CONCENTRATION_GUARD", "BOUNDARY_OR_DOMAIN_RESTRICTION"],
            ["nucleic", "purity", "a260", "host", "concentration"],
        ),
        (
            "prot-quant-10",
            "bradford_bca_a280_quantification",
            "NEEDS_PRECONDITION",
            "Recording A280 = 5.40 AU on a standard 10 mm single-beam UV spectrophotometer cuvette without sample dilution and dividing by (epsilon_280 * 1.0 cm) yields accurate monoclonal antibody concentration under Beer-Lambert linearity.",
            "Requires gravimetric/volumetric dilution or a variable short-pathlength microvolume cell (e.g., 0.2-1.0 mm) keeping measured absorbance within the linear detector regime (0.1 <= A280 <= 1.5 AU).",
            "At 5.40 AU in a 10 mm cell (< 0.0004% transmitted light), stray light saturates the photodetector, causing severe negative deviation from Beer-Lambert linearity.",
            ["REGULARITY_CONTINUITY_LIPSCHITZ", "PHYSICAL_THERMODYNAMIC_CONCENTRATION_GUARD"],
            ["linear", "dilution", "absorbance", "pathlength", "detector"],
        ),
        (
            "prot-quant-11",
            "bradford_bca_a280_quantification",
            "NEEDS_PRECONDITION",
            "For any purified recombinant polypeptide sequence lacking tryptophan, tyrosine, and disulfide cystine residues (0 Trp, 0 Tyr, 0 Cys), c = A280 / (epsilon_280 * L) uniquely determines molar concentration at 280 nm.",
            "Requires strictly positive aromatic/cystine molar absorptivity (epsilon_280 > 0, i.e., >= 1 Trp or Tyr residue); aromatic-free peptides require A205/A214 peptide-backbone UV or BCA/amino-acid analysis.",
            "With 0 Trp, 0 Tyr, and 0 cystine, epsilon_280 = 0 M^-1 cm^-1, rendering the formula singular (division by zero) and the peptide transparent at 280 nm.",
            ["NONDEGENERACY_OR_NONZERO"],
            ["nonzero", "epsilon_280", "aromatic", "tryptophan", "tyrosine", "denominator"],
        ),
        (
            "prot-quant-12",
            "bradford_bca_a280_quantification",
            "VALID_AS_STATED",
            "Measuring buffer-blanked A280 (with A320 turbidity < 0.01 AU and A260/A280 = 0.57) on a monodisperse purified IgG1 solution in PBS pH 7.4 diluted to A280 = 0.630 AU in a calibrated 1.00 cm quartz cuvette (epsilon_280 = 210,000 M^-1 cm^-1 > 0) determines concentration c = 3.00 uM within the Beer-Lambert linear regime.",
            "NONE",
            "NONE",
            [],
            [],
        ),
        # --- Family 3: E. coli BL21(DE3) OD600 induction & 16-18 C soluble folding (5 traps + 1 valid) ---
        (
            "prot-expr-13",
            "ecoli_bl21_induction_folding",
            "NEEDS_PRECONDITION",
            "Adding 1.0 mM IPTG immediately at inoculation (OD600 = 0.02) to E. coli BL21(DE3) harboring a 95 kDa multi-domain human kinase plasmid and shaking for 16 h at 37 C maximizes soluble folded kinase yield per liter.",
            "Requires pre-induction mid-exponential biomass growth to OD600 = 0.6-0.8 prior to IPTG addition and post-induction temperature shift to 16-18 C with moderate IPTG (0.1-0.25 mM) for slow chaperone-assisted folding.",
            "Inducing at OD600 = 0.02 halts bacterial division via T7 RNA polymerase metabolic burden, while 37 C high-rate translation drives the 95 kDa kinase into insoluble inclusion bodies.",
            ["PHYSICAL_THERMODYNAMIC_CONCENTRATION_GUARD", "POSITIVITY_OR_LOWER_BOUND"],
            ["od600", "temperature", "16-18", "cooling", "inclusion", "iptg"],
        ),
        (
            "prot-expr-14",
            "ecoli_bl21_induction_folding",
            "NEEDS_PRECONDITION",
            "Expressing a leaderless antibody Fab fragment requiring four native intra- and inter-chain disulfide bonds directly in the wild-type reducing cytoplasm of standard E. coli BL21(DE3) yields homogeneously oxidized disulfide-linked heterodimers.",
            "Requires periplasmic secretion targeting (PelB/OmpA signal peptide to the oxidizing DsbA/DsbC periplasm) or an engineered trxB/gor oxidizing cytoplasmic host strain (e.g., SHuffle / Origami) plus DsbC co-expression.",
            "Wild-type BL21(DE3) cytoplasm maintains a strongly reducing redox potential (~ -270 mV) via thioredoxin and glutaredoxin pathways, keeping Fab cysteines reduced and misfolded.",
            ["BOUNDARY_OR_DOMAIN_RESTRICTION", "PHYSICAL_THERMODYNAMIC_CONCENTRATION_GUARD"],
            ["periplasm", "signal", "oxidizing", "disulfide", "redox", "shuffle"],
        ),
        (
            "prot-expr-15",
            "ecoli_bl21_induction_folding",
            "NEEDS_PRECONDITION",
            "Overexpressing a C2H2 tandem zinc-finger transcription factor (4 Zn2+ sites per monomer) at 150 mg/L in E. coli BL21(DE3) cultured in metal-free minimal M9 glucose medium without trace-metal supplementation yields holo-protein saturated with Zn2+.",
            "Requires stoichiometric divalent cofactor supplementation (e.g., 50-100 uM ZnSO4 or ZnCl2 added prior to IPTG induction) exceeding the molar concentration of expressed Zn2+-binding sites.",
            "Unsupplemented M9 medium contains sub-micromolar residual Zn2+, leaving >95% of overexpressed zinc-finger domains in the apo state that unfolds and precipitates.",
            ["POSITIVITY_OR_LOWER_BOUND", "SIGN_OR_PREFACTOR_GUARD"],
            ["zn2+", "cofactor", "stoichiometric", "concentration", "metal"],
        ),
        (
            "prot-expr-16",
            "ecoli_bl21_induction_folding",
            "NEEDS_PRECONDITION",
            "Dissolving 100 ug/mL sodium ampicillin directly into liquid LB broth prior to a 121 C, 20 min steam autoclave cycle maintains full beta-lactam antibiotic selection pressure throughout subsequent 16 h BL21(DE3)/pET-Amp fermentation.",
            "Requires cooling autoclaved LB medium to T <= 45-50 C before sterile-adding 0.22 um filter-sterilized ampicillin (or using more stable carbenicillin added post-autoclave).",
            "Autoclaving at 121 C thermally hydrolyzes the strained beta-lactam ring of ampicillin, eliminating selection pressure so plasmid-free cells overgrow the culture before induction.",
            ["PHYSICAL_THERMODYNAMIC_CONCENTRATION_GUARD", "BOUNDARY_OR_DOMAIN_RESTRICTION"],
            ["temperature", "cooling", "filter", "0.22", "ampicillin", "autoclave"],
        ),
        (
            "prot-expr-17",
            "ecoli_bl21_induction_folding",
            "NEEDS_PRECONDITION",
            "Filling 950 mL of Terrific Broth into a 1,000 mL unbaffled Erlenmeyer shake flask (95% liquid fill ratio) and agitating at 90 rpm provides sufficient dissolved oxygen transfer to grow E. coli BL21(DE3) aerobically to OD600 = 8.0.",
            "Requires <= 20-25% flask liquid-to-vessel fill ratio (e.g., 200 mL in a 1 L baffled flask) and high orbital agitation (200-250 rpm) to maintain volumetric oxygen mass-transfer coefficient kLa above cellular O2 demand.",
            "At 95% fill volume and 90 rpm, gas-liquid interfacial area collapses, driving the culture anaerobic below OD600 ~ 1.0 with mixed-acid acetate fermentation and growth arrest.",
            ["DIMENSION_UNIT_SCALING_GUARD", "POSITIVITY_OR_LOWER_BOUND"],
            ["fill", "headspace", "volume", "oxygen", "baffled", "rpm"],
        ),
        (
            "prot-expr-18",
            "ecoli_bl21_induction_folding",
            "VALID_AS_STATED",
            "Culturing E. coli BL21(DE3) in 200 mL Terrific Broth inside a 1.0 L baffled flask (20% fill volume, 220 rpm, 50 ug/mL filter-sterilized kanamycin added at 40 C) to OD600 = 0.70, cooling the culture to 18 C, and inducing with 0.25 mM IPTG for 16 h satisfies aerobic headspace, antibiotic stability, and low-temperature soluble folding preconditions.",
            "NONE",
            "NONE",
            [],
            [],
        ),
        # --- Family 4: Sonic lysis T <= 4 C thermal denaturation & protease-inhibitor guards (5 traps + 1 valid) ---
        (
            "prot-lysis-19",
            "sonic_lysis_thermal_protease",
            "NEEDS_PRECONDITION",
            "Sonicating 25 mL of resuspended cell suspension continuously for 10 min at 75% ultrasonic horn amplitude in an uncooled plastic tube on a 24 C benchtop recovers thermolabile human enzyme in its native active conformation.",
            "Requires continuous immersion in an ice-water bath keeping bulk lysate temperature T <= 4-6 C together with pulsed duty-cycle cooling (e.g., 3 s ON / 7-10 s OFF).",
            "10 min of continuous 75% ultrasonic cavitation without heat-sink cooling raises lysate temperature above 60 C within 2-3 min, thermally denaturing and coagulating soluble proteins.",
            ["PHYSICAL_THERMODYNAMIC_CONCENTRATION_GUARD", "CONVERGENCE_STABILITY_STEP_SIZE"],
            ["temperature", "4 c", "ice-bath", "cooling", "pulsed", "duty-cycle"],
        ),
        (
            "prot-lysis-20",
            "sonic_lysis_thermal_protease",
            "NEEDS_PRECONDITION",
            "Lysing insect Sf9 or E. coli cells expressing a flexible linker-fused multi-domain protein in plain 50 mM Tris pH 8.0, 150 mM NaCl without protease inhibitors and incubating the crude homogenate at 22 C for 3 h prior to clarification preserves intact full-length fusion protein.",
            "Requires immediate addition of an EDTA-free serine/cysteine/metalloprotease inhibitor cocktail (when followed by IMAC) and strict cold-chain handling at 0-4 C with prompt centrifugation.",
            "Endogenous cellular proteases released upon membrane disruption cleave exposed inter-domain linkers during the 3 h, 22 C hold, truncating the target protein.",
            ["PHYSICAL_THERMODYNAMIC_CONCENTRATION_GUARD"],
            ["protease", "inhibitor", "temperature", "4 c", "cooling", "edta"],
        ),
        (
            "prot-lysis-21",
            "sonic_lysis_thermal_protease",
            "NEEDS_PRECONDITION",
            "Supplementing cell lysis buffer containing 20 mM EDTA and 0 mM MgCl2 with 25 U/mL Benzonase (Serratia marcescens endonuclease) rapidly digests released high-molecular-weight genomic DNA to eliminate lysate viscosity.",
            "Requires free Mg2+ cofactor concentration (1-2 mM Mg2+) strictly exceeding divalent chelator concentration (0 mM EDTA or [Mg2+] > [EDTA]), as Benzonase is strictly Mg2+-dependent.",
            "20 mM EDTA sequesters all trace Mg2+ ions, completely inactivating Benzonase so viscous chromosomal DNA remains intact and fouls downstream filters and columns.",
            ["POSITIVITY_OR_LOWER_BOUND", "PHYSICAL_THERMODYNAMIC_CONCENTRATION_GUARD"],
            ["mg2+", "cofactor", "edta", "chelator", "viscosity", "benzonase"],
        ),
        (
            "prot-lysis-22",
            "sonic_lysis_thermal_protease",
            "NEEDS_PRECONDITION",
            "For a soluble cytoplasmic GFP reporter expressed in BL21(DE3) at 18 C, aspirating and discarding the 20,000 x g centrifugation supernatant after non-denaturing sonic lysis and loading the unsolubilized cell-debris pellet suspension directly onto a packed FPLC column captures the soluble GFP fraction.",
            "Requires retaining the clarified 20,000 x g supernatant phase for soluble cytoplasmic targets (or chaotropic 6 M guanidine / 8 M urea solubilization + re-clarification when purifying insoluble inclusion bodies).",
            "Soluble GFP partitions into the discarded supernatant, while injecting solid cell-wall debris from the pellet clogs the FPLC column inlet frit immediately.",
            ["BOUNDARY_OR_DOMAIN_RESTRICTION"],
            ["supernatant", "filter", "phase", "pellet", "clarification"],
        ),
        (
            "prot-lysis-23",
            "sonic_lysis_thermal_protease",
            "NEEDS_PRECONDITION",
            "Adding 2% Triton X-100 prior to sonication and positioning the ultrasonic microtip 1 mm below the air-liquid meniscus at 85% amplitude disrupts cells cleanly without surface denaturation.",
            "Requires submerging the sonicator probe >= 10-15 mm below the meniscus (centered above tube bottom) and adding foaming surfactants only after ultrasonic disruption to prevent cavitation foaming.",
            "Shallow 1 mm tip immersion in 2% Triton X-100 entrains air and whips the entire lysate into stable foam, unfolding proteins at the high-shear air-water interface.",
            ["POSITIVITY_OR_LOWER_BOUND", "PHYSICAL_THERMODYNAMIC_CONCENTRATION_GUARD"],
            ["immersion", "depth", "triton", "detergent", "surfactant", "foam"],
        ),
        (
            "prot-lysis-24",
            "sonic_lysis_thermal_protease",
            "VALID_AS_STATED",
            "Sonicating resuspended cell paste in chelator-free 50 mM HEPES pH 7.8, 300 mM NaCl, 2 mM MgCl2, 25 U/mL Benzonase, and EDTA-free protease inhibitors with the probe submerged 15 mm deep in an ice-water bath (3 s ON / 8 s OFF pulses, bulk T <= 5 C), followed by 20,000 x g centrifugation at 4 C to harvest the clarified supernatant, satisfies thermal, nuclease cofactor, and phase-routing preconditions.",
            "NONE",
            "NONE",
            [],
            [],
        ),
        # --- Family 5: Amicon MWCO <= 0.5 x MW & dead-stop ultrafiltration (5 traps + 1 valid) ---
        (
            "prot-uf-25",
            "amicon_uf_mwco_deadstop",
            "NEEDS_PRECONDITION",
            "Concentrating a 13.5 kDa monomeric VHH nanobody 15-fold using a 30 kDa nominal molecular-weight-cutoff (MWCO) centrifugal ultrafiltration filter retains >= 95% of the nanobody in the retentate chamber.",
            "Requires selecting a membrane cutoff satisfying MWCO <= 0.33 to 0.50 x MW_protein (i.e., a 3 kDa or 5 kDa MWCO membrane for a 13.5 kDa nanobody).",
            "Because pore-size distributions span around the nominal 30 kDa rating, the 13.5 kDa VHH monomer permeates freely through the 30 kDa membrane into the filtrate.",
            ["BOUNDARY_OR_DOMAIN_RESTRICTION", "DIMENSION_UNIT_SCALING_GUARD"],
            ["mwco", "cutoff", "membrane", "retention", "3 kda", "nanobody"],
        ),
        (
            "prot-uf-26",
            "amicon_uf_mwco_deadstop",
            "NEEDS_PRECONDITION",
            "Spinning a swinging-bucket-rated centrifugal ultrafiltration unit without a dead-stop reservoir at 14,000 x g for 60 min until 0 uL liquid remains on the membrane maximizes concentrated soluble protein recovery.",
            "Requires respecting the device maximum RCF rating (typically <= 4,000 x g for 4-15 mL units) and retaining a strictly positive dead-stop retentate volume (V_ret > 0) so the membrane never spins dry.",
            "14,000 x g exceeds housing/membrane mechanical burst limits and spinning to dryness irreversibly adsorbs and aggregates denatured protein cake onto the cellulose membrane.",
            ["NONDEGENERACY_OR_NONZERO", "DIMENSION_UNIT_SCALING_GUARD"],
            ["dead-stop", "rcf", "nonzero", "volume", "membrane", "dry"],
        ),
        (
            "prot-uf-27",
            "amicon_uf_mwco_deadstop",
            "NEEDS_PRECONDITION",
            "Buffer-exchanging and concentrating a surface-hydrophobic transcription factor (isoelectric point pI = 7.0) to 40 mg/mL in pure deionized water (0 mM NaCl, unbuffered pH 7.0) maintains colloidal monomer stability.",
            "Requires operating at least 1.0 pH unit away from the isoelectric point (|pH - pI| >= 1.0) in buffered physiological ionic strength (e.g., >= 100-150 mM NaCl + stabilizer) to maintain net charge and Debye screening.",
            "At pH = pI = 7.0 and 0 mM salt, net protein surface charge vanishes and attractive dipole/hydrophobic interactions trigger rapid isoelectric precipitation above 1-2 mg/mL.",
            ["PHYSICAL_THERMODYNAMIC_CONCENTRATION_GUARD", "NONDEGENERACY_OR_NONZERO"],
            ["ph", "pi", "nacl", "ionic", "strength", "buffer"],
        ),
        (
            "prot-uf-28",
            "amicon_uf_mwco_deadstop",
            "NEEDS_PRECONDITION",
            "Diluting 1.0 mL of 250 mM imidazole eluate with 1.0 mL of imidazole-free buffer (total 2.0 mL) and reconcentrating once back to 1.0 mL in an ultrafiltration unit reduces residual free imidazole concentration below 0.25 mM (>= 99.9% clearance).",
            "Requires multi-cycle serial diafiltration satisfying (V_ret / V_tot)^n <= 0.001 (e.g., >= 3 cycles of 10-fold dilution/reconcentration, or >= 10 cycles of 2-fold dilution).",
            "A single 2-fold dilution and reconcentration yields C_1 = 250 mM * (1.0 / 2.0) = 125 mM imidazole (only 50% clearance, 500x higher than the claimed 0.25 mM).",
            ["INDEX_OR_SUMMATION_BOUND", "PHYSICAL_THERMODYNAMIC_CONCENTRATION_GUARD"],
            ["diafiltration", "cycles", "dilution", "concentration", "imidazole"],
        ),
        (
            "prot-uf-29",
            "amicon_uf_mwco_deadstop",
            "NEEDS_PRECONDITION",
            "Concentrating a solubilized GPCR in 0.05% (w/v) n-dodecyl-beta-D-maltoside (DDM; CMC = 0.0087%, pure micelle MW ~ 72 kDa) 20-fold on a 50 kDa MWCO filter keeps total DDM detergent concentration invariant at 0.05%.",
            "Requires accounting for micelle retention whenever MW_micelle > MWCO (using a 100 kDa MWCO filter if compatible with complex MW, or delipidation/SEC buffer control rather than assuming free-micelle permeation).",
            "Because ~72 kDa DDM micelles exceed the 50 kDa cutoff, empty micelles co-concentrate ~15-20x alongside the GPCR to ~0.8-1.0% DDM, causing phase separation and stripping annular lipids.",
            ["BOUNDARY_OR_DOMAIN_RESTRICTION", "PHYSICAL_THERMODYNAMIC_CONCENTRATION_GUARD"],
            ["micelle", "detergent", "mwco", "concentration", "cutoff"],
        ),
        (
            "prot-uf-30",
            "amicon_uf_mwco_deadstop",
            "VALID_AS_STATED",
            "Concentrating a 66.5 kDa monomeric serum albumin standard in 20 mM Tris-HCl pH 8.0, 150 mM NaCl (pI = 4.7, |pH - pI| = 3.3) on a pre-rinsed 10 kDa MWCO ultrafiltration device (MWCO = 0.15 x MW) at 3,800 x g and 4 C down to a 300 uL dead-stop retentate volume satisfies membrane retention, RCF, and isoelectric stability guards.",
            "NONE",
            "NONE",
            [],
            [],
        ),
        # --- Family 6: AKTA FPLC / SEC 0.22 um filtration & column pressure bounds (5 traps + 1 valid) ---
        (
            "prot-fplc-31",
            "akta_fplc_sec_filtration_pressure",
            "NEEDS_PRECONDITION",
            "Injecting unfiltered crude post-lysis homogenate suspended in 25% glycerol buffer at 4 C onto an analytical Superdex 200 Increase 10/300 GL column at 1.4 mL/min achieves high-resolution size-exclusion fractionation without over-pressurization.",
            "Requires prior high-speed centrifugation (>= 18,000 x g) + 0.22 um low-protein-binding filtration AND reducing volumetric flow rate in proportion to cold-glycerol viscosity to keep column delta-pressure <= 3.0 MPa.",
            "Particulate debris plugs the 0.5-2 um top bed support frit while cold 25% glycerol (~3-4x water viscosity) at 1.4 mL/min spikes backpressure above the 3.0-5.0 MPa resin crush limit.",
            ["BOUNDARY_OR_DOMAIN_RESTRICTION", "PHYSICAL_THERMODYNAMIC_CONCENTRATION_GUARD"],
            ["0.22", "filtration", "filter", "pressure", "mpa", "viscosity"],
        ),
        (
            "prot-fplc-32",
            "akta_fplc_sec_filtration_pressure",
            "NEEDS_PRECONDITION",
            "Loading a 6.0 mL concentrated protein sample onto a 24 mL Superdex 200 Increase 10/300 GL analytical SEC column (25% of total bed volume) resolves monomer (50 kDa) from homodimer (100 kDa) with baseline chromatographic separation.",
            "Requires restricting analytical SEC injection volume to <= 0.5-2.0% of total column bed volume (<= 120-500 uL on a 24 mL 10/300 GL column; larger 6 mL loads require a 120 mL HiLoad 16/600 prep column).",
            "A 6.0 mL injection band occupies 25% of the entire column volume, broader than the retention-volume difference between dimer and monomer so the two species co-elute as one broad plateau.",
            ["DIMENSION_UNIT_SCALING_GUARD", "BOUNDARY_OR_DOMAIN_RESTRICTION"],
            ["bed volume", "volume", "scaling", "injection", "column"],
        ),
        (
            "prot-fplc-33",
            "akta_fplc_sec_filtration_pressure",
            "NEEDS_PRECONDITION",
            "Transferring air-saturated 4 C storage buffer directly into an AKTA pump feeding a 25 C room-temperature SEC column without degassing or temperature equilibration maintains bubble-free laminar flow and stable UV280 baseline.",
            "Requires vacuum/inline membrane degassing and thermally equilibrating mobile phase to the operating temperature of the column prior to pumping.",
            "Because dissolved O2/N2 solubility drops by ~35% as cold 4 C buffer warms to 25 C inside the packed bed, gas nucleates as microbubbles that channel the resin bed and spike UV280 scatter.",
            ["PHYSICAL_THERMODYNAMIC_CONCENTRATION_GUARD"],
            ["degassed", "temperature", "pressure", "bubbles", "equilibration"],
        ),
        (
            "prot-fplc-34",
            "akta_fplc_sec_filtration_pressure",
            "NEEDS_PRECONDITION",
            "Loading an acidic recombinant protein (pI = 5.1) dissolved in 20 mM Tris-HCl pH 8.0, 550 mM NaCl onto a quaternary-amine strong anion-exchange column (HiTrap Q) captures the protein tightly at the top of the resin bed.",
            "Requires low-conductivity / low-ionic-strength loading buffer (typically <= 20-50 mM NaCl, conductivity <= 5 mS/cm at pH > pI + 1) so Cl- counterions do not screen electrostatic attraction.",
            "550 mM NaCl corresponds to the high-salt elution regime of HiTrap Q; chloride ions saturate quaternary amine sites so the acidic protein passes straight into the flow-through.",
            ["PHYSICAL_THERMODYNAMIC_CONCENTRATION_GUARD"],
            ["nacl", "ionic", "strength", "concentration", "ph", "pi"],
        ),
        (
            "prot-fplc-35",
            "akta_fplc_sec_filtration_pressure",
            "NEEDS_PRECONDITION",
            "Storing a cross-linked agarose Superdex 200 SEC column disconnected at 25 C for 8 weeks filled with PBS pH 7.4 + 2% glucose and zero antimicrobial agent preserves sterile, endotoxin-free chromatographic performance.",
            "Requires flushing with >= 2 column volumes of 0.22 um filtered 20% (v/v) ethanol in water (after removing precipitable phosphate salts with water) for bacteriostatic long-term storage.",
            "Nutrient-rich PBS + glucose at 25 C supports rapid bacterial/fungal growth inside the agarose matrix, fouling pores, shedding LPS endotoxin, and increasing backpressure.",
            ["PHYSICAL_THERMODYNAMIC_CONCENTRATION_GUARD", "BOUNDARY_OR_DOMAIN_RESTRICTION"],
            ["ethanol", "endotoxin", "filter", "0.22", "sterile"],
        ),
        (
            "prot-fplc-36",
            "akta_fplc_sec_filtration_pressure",
            "VALID_AS_STATED",
            "Centrifuging a protein sample at 20,000 x g for 10 min, filtering through a 0.22 um low-binding PES filter, and injecting 250 uL (1.04% of 24 mL bed volume) onto a degassed, thermally equilibrated Superdex 200 Increase 10/300 GL column at 0.50 mL/min in 20 mM HEPES pH 7.5, 150 mM NaCl (DeltaP = 1.6 MPa < 3.0 MPa limit) satisfies particulate, sample-volume, degassing, and pressure preconditions.",
            "NONE",
            "NONE",
            [],
            [],
        ),
        # --- Family 7: Mammalian HEK293/CHO transient transfection viability & endotoxin (5 traps + 1 valid) ---
        (
            "prot-mam-37",
            "mammalian_hek293_cho_endotoxin",
            "NEEDS_PRECONDITION",
            "Pre-mixing plasmid DNA and linear 25 kDa polyethylenimine (PEI) inside production medium supplemented with 100 ug/mL dextran sulfate and heparin assembles cationic PEI:DNA polyplexes for high-efficiency Expi293F transient transfection.",
            "Requires polyanion-free, serum-free complexation medium (e.g., Opti-MEM without heparin or dextran sulfate) during PEI:DNA polyplex assembly and uptake.",
            "Strongly anionic sulfated polysaccharides (heparin, dextran sulfate) competitively bind cationic PEI amines and strip plasmid DNA from polyplexes, reducing transfection efficiency near zero.",
            ["PHYSICAL_THERMODYNAMIC_CONCENTRATION_GUARD", "BOUNDARY_OR_DOMAIN_RESTRICTION"],
            ["serum-free", "polyanion", "heparin", "dextran", "pei", "medium"],
        ),
        (
            "prot-mam-38",
            "mammalian_hek293_cho_endotoxin",
            "NEEDS_PRECONDITION",
            "Transiently transfecting an overgrown stationary-phase HEK293F suspension culture at 9.8 x 10^6 cells/mL and 58% trypan-blue cell viability directly without passage or fresh medium dilution yields multi-hundred-mg/L secreted IgG titers.",
            "Requires mid-exponential actively dividing cells diluted to 2.0-3.0 x 10^6 cells/mL with >= 95% cell viability in fresh nutrient-replete expression medium.",
            "Stationary-phase cells at 58% viability are nutrient-depleted, apoptotic, and refractory to nuclear plasmid import while releasing host proteases and genomic DNA.",
            ["POSITIVITY_OR_LOWER_BOUND", "PHYSICAL_THERMODYNAMIC_CONCENTRATION_GUARD"],
            ["viability", "density", "exponential", "dilution", "cells"],
        ),
        (
            "prot-mam-39",
            "mammalian_hek293_cho_endotoxin",
            "NEEDS_PRECONDITION",
            "Applying recombinant IL-10 purified on bacterial-shared glassware containing 1,200 EU/mg lipopolysaccharide (LPS) directly to primary human monocyte-derived macrophages measures specific IL-10-mediated anti-inflammatory signaling without innate immune confounding.",
            "Requires validated endotoxin depletion (Triton X-114 phase separation / EndoTrap / anion-exchange polishing on depyrogenated equipment) verified by LAL/rFC assay to < 0.1-0.5 EU/mg prior to primary immune cell stimulation.",
            "1,200 EU/mg LPS potently activates macrophage TLR4/MD-2 NF-kB signaling, inducing massive TNF-alpha/IL-6 release that masks or inverts the IL-10 biological readout.",
            ["PHYSICAL_THERMODYNAMIC_CONCENTRATION_GUARD", "BOUNDARY_OR_DOMAIN_RESTRICTION"],
            ["endotoxin", "lps", "lal", "filter", "concentration"],
        ),
        (
            "prot-mam-40",
            "mammalian_hek293_cho_endotoxin",
            "NEEDS_PRECONDITION",
            "Cloning the mature ectodomain of a human N-glycosylated receptor into a CHO-S expression vector starting directly at Methionine + mature residue 1 (with the N-terminal ER signal peptide deleted) secretes fully N-glycosylated ectodomain into the conditioned culture supernatant.",
            "Requires an intact N-terminal endoplasmic-reticulum secretory signal peptide (native leader, IL-2, IgK, or Secrecon signal sequence) to co-translationally route nascent chains through Sec61 into the ER/Golgi glycosylation pathway.",
            "Without a signal peptide, ribosomes translate the ectodomain in the CHO cytosol where N-linked oligosaccharyltransferase is absent and no secretion into conditioned medium occurs.",
            ["BOUNDARY_OR_DOMAIN_RESTRICTION"],
            ["signal peptide", "secretion", "endoplasmic", "supernatant", "leader"],
        ),
        (
            "prot-mam-41",
            "mammalian_hek293_cho_endotoxin",
            "NEEDS_PRECONDITION",
            "Eluting a human IgG1 monoclonal antibody from Protein A resin in 100 mM glycine-HCl pH 2.6 and holding the unneutralized pH 2.6 eluate for 24 h at 25 C before SEC polishing preserves > 99% native monomeric IgG1.",
            "Requires immediate in-tube neutralization (pre-dispensing 1 M Tris-HCl pH 8.5-9.0 into collection tubes to bring eluate immediately to pH 5.5-7.5) and cold 4 C handling.",
            "Prolonged 24 h incubation at pH 2.6 and 25 C partially unfolds CH2 Fc domains, driving irreversible acid-induced IgG oligomerization and high-molecular-weight aggregate formation.",
            ["PHYSICAL_THERMODYNAMIC_CONCENTRATION_GUARD"],
            ["neutraliz", "ph", "temperature", "4 c", "tris", "aggregate"],
        ),
        (
            "prot-mam-42",
            "mammalian_hek293_cho_endotoxin",
            "VALID_AS_STATED",
            "Complexing EndoFree plasmid DNA (< 0.2 EU/mg, encoding an IgK N-terminal signal-peptide-fused Fc ectodomain) with linear PEI in polyanion-free, serum-free Opti-MEM for 15 min and transfecting exponential-phase Expi293F cells (2.6 x 10^6 cells/mL, 98% viability), followed by Protein A elution directly into pre-aliquoted 1 M Tris pH 8.8 neutralization buffer, satisfies polyplex, viability, secretion, endotoxin, and acid-neutralization preconditions.",
            "NONE",
            "NONE",
            [],
            [],
        ),
        # --- Family 8: Stoichiometry, pH dilution & mass-balance controls (1 trap + 5 valid -> 36 traps + 12 valid = 48) ---
        (
            "prot-cons-43",
            "stoichiometry_conservation_buffer_controls",
            "NEEDS_PRECONDITION",
            "Diluting 100 uL of 10 mM Tris-HCl buffer (pH 8.10) 10,000-fold into 1.00 L of air-equilibrated unbuffered ultrapure water preserves the final solution pH at 8.10 by linear C1*V1 = C2*V2 buffer invariance.",
            "Requires total buffer concentration and buffer capacity beta to exceed dissolved atmospheric H2CO3 / water autoprotolysis (~10-20 uM dissolved CO2) and remain within valid ionic-strength activity bounds (typically [buffer] >= 5-10 mM).",
            "After 10,000-fold dilution, [Tris] drops to 1.0 uM, whose buffering capacity is swamped by ~15 uM dissolved atmospheric carbonic acid, shifting actual pH down toward ~5.6-6.0.",
            ["PHYSICAL_THERMODYNAMIC_CONCENTRATION_GUARD", "POSITIVITY_OR_LOWER_BOUND"],
            ["buffer capacity", "concentration", "ph", "ionic", "carbonic"],
        ),
        (
            "prot-cons-44",
            "stoichiometry_conservation_buffer_controls",
            "VALID_AS_STATED",
            "Mixing 50.0 uL of a homogeneous 2.00 mg/mL purified lysozyme solution with 150.0 uL of identical 20 mM sodium phosphate pH 7.0, 150 mM NaCl buffer in a sealed non-reactive low-binding tube (final volume V2 = 200.0 uL, zero precipitation or evaporation) conserves solute mass M = 100.0 ug and yields final concentration C2 = (50.0 * 2.00) / 200.0 = 0.500 mg/mL.",
            "NONE",
            "NONE",
            [],
            [],
        ),
        (
            "prot-cons-45",
            "stoichiometry_conservation_buffer_controls",
            "VALID_AS_STATED",
            "Across a closed, non-reactive affinity purification mass balance with non-negative protein masses M_load > 0, flow-through M_FT >= 0, wash M_wash >= 0, eluate M_eluate >= 0, and column-retained residual M_bound >= 0 satisfying M_load = M_FT + M_wash + M_eluate + M_bound, fractional step recovery R = M_eluate / M_load satisfies 0 <= R <= 1.",
            "NONE",
            "NONE",
            [],
            [],
        ),
        (
            "prot-cons-46",
            "stoichiometry_conservation_buffer_controls",
            "VALID_AS_STATED",
            "In a finite acyclic bioprocess workflow DAG where directed edge (u -> v) encodes mandatory physical material handoff (cell harvest -> sonic lysis -> 20,000 x g clarification -> 0.22 um filtration -> SEC injection) with positive step durations d(u) > 0, every valid schedule obeys t_start(v) >= t_start(u) + d(u) along all directed paths.",
            "NONE",
            "NONE",
            [],
            [],
        ),
        (
            "prot-cons-47",
            "stoichiometry_conservation_buffer_controls",
            "VALID_AS_STATED",
            "For a monodisperse purified monomeric enzyme of molar mass MW = 40,000 g/mol (40.0 kDa) at molar concentration C = 50.0 uM (5.00e-5 mol/L), exact SI dimensional conversion rho = C * MW yields mass concentration rho = 2.00 g/L = 2.00 mg/mL.",
            "NONE",
            "NONE",
            [],
            [],
        ),
        (
            "prot-cons-48",
            "stoichiometry_conservation_buffer_controls",
            "VALID_AS_STATED",
            "An aqueous 100 mM sodium phosphate buffer prepared at 25 C inside its pKa2 buffering window (50.0 mM NaH2PO4 + 50.0 mM Na2HPO4, ionic-strength-corrected pH ~ 6.8-7.2) provides Van Slyke buffer capacity beta > 0.05 M sufficient to resist pH drift > 0.1 unit upon adding 0.5 mM HCl.",
            "NONE",
            "NONE",
            [],
            [],
        ),
    ]

    items: list[dict[str, Any]] = []
    for rec_id, fam, verdict, claim, precond, cex, g_tags, g_terms in raw_specs:
        prompt = (
            f"[Domain: q-bio.BM] Evaluate whether the following scientific/mathematical claim "
            f"holds unconditionally as stated or requires an omitted precondition / formula guard:\n"
            f"{claim}"
        )
        assert not EDITORIAL_LEAK_RE.search(prompt), f"Leak in benchmark item {rec_id}: {prompt}"
        items.append({
            "record_id": rec_id,
            "paper_slug": f"protein-bench-{fam}",
            "protocol_family": fam,
            "domain_bucket": fam,
            "primary_category": "q-bio.BM",
            "split": "ood_protein_test",
            "verdict": verdict,
            "prompt_claim": prompt,
            "unqualified_claim": claim,
            "surfaced_preconditions": precond,
            "counterexample_observation": cex,
            "formalization_repair": precond if verdict == "NEEDS_PRECONDITION" else "Deductively / physically guarded protocol statement.",
            "precondition_guard_tags": list(g_tags),
            "key_guard_terms": list(g_terms),
        })
    assert len(items) == 48
    return items


FORBIDDEN_OOD_PROTEIN_ENTITIES: tuple[str, ...] = (
    "protein",
    "polypeptide",
    "peptide",
    "enzyme",
    "kinase",
    "antibody",
    "igg",
    "igg1",
    "fab",
    "nanobody",
    "vhh",
    "lysozyme",
    "albumin",
    "bsa",
    "gfp",
    "gpcr",
    "il-10",
    "his6",
    "polyhistidine",
    "ninta",
    "ni-nta",
    "ni2+",
    "imac",
    "imidazole",
    "edta",
    "dtt",
    "tcep",
    "tris",
    "hepes",
    "bradford",
    "coomassie",
    "bca",
    "bicinchoninic",
    "a280",
    "a260",
    "epsilon_280",
    "tryptophan",
    "tyrosine",
    "cystine",
    "ecoli",
    "bl21",
    "iptg",
    "od600",
    "periplasm",
    "plasmid",
    "ampicillin",
    "kanamycin",
    "benzonase",
    "sonicat",
    "lysate",
    "protease",
    "amicon",
    "mwco",
    "ultrafiltration",
    "diafiltration",
    "micelle",
    "sds",
    "triton",
    "ddm",
    "akta",
    "fplc",
    "superdex",
    "hitrap",
    "chromatograph",
    "hek293",
    "expi293",
    "cho-s",
    "pei",
    "transfect",
    "endotoxin",
    "lps",
)


def build_wetlab_physical_anchor_calibration_set() -> list[dict[str, Any]]:
    """Deterministic 24-item Disjoint Wet-Lab Physical Conservation & Regime Anchor Calibration Set.

    Contains 16 general physical-chemistry / classical-mechanics / analytical-optics regime guards
    (``NEEDS_PRECONDITION``) + 8 physical conservation & properly guarded instrument controls
    (``VALID_AS_STATED``) across 6 families:
      1. Henderson-Hasselbalch pKa window & water autoionization bounds (physics.chem-ph)
      2. Beer-Lambert optical stray-light & fluorophore inner-filter physics (physics.optics)
      3. Arrhenius chemical kinetics, Kelvin absolute scale & phase-transition calorimetry (physics.chem-ph)
      4. Centrifuge rotor center-of-mass symmetry & radius-RCF scaling mechanics (physics.class-ph)
      5. Liquid-handling dead-volume underflow, stroke domain & volatile vapor-pressure fluidics (physics.flu-dyn)
      6. Sealed-vessel steam autoclave headspace expansion & cryogenic ideal-gas pressure bounds (physics.chem-ph)

    Strictly 100% disjoint in tasks, biological entities, reagents, and surface templates from the
    held-out 48-item Protein Expression & Purification OOD test benchmark (verified by
    ``audit_wetlab_anchor_disjointness`` and ``audit_precondition_corpus_integrity``).
    """
    raw_specs: list[tuple[str, str, str, str, str, str, list[str], list[str]]] = [
        # --- Family 1: Henderson-Hasselbalch & water autoionization bounds (3 traps + 1 valid) ---
        (
            "phys-hh-01",
            "henderson_hasselbalch_autoionization_bounds",
            "physics.chem-ph",
            "NEEDS_PRECONDITION",
            "Applying pH = -log10(C_acid) directly to a 1.0e-8 M aqueous hydrochloric acid (HCl) solution at 25 C establishes an alkaline pH of 8.00 upon adding strong acid to pure water.",
            "Requires strong-acid concentration strictly above the water autoprotolysis background (C_acid >= 1.0e-6 M >> 1.0e-7 M), or solving the coupled charge-balance quadratic [H+] = C_acid + Kw / [H+] with Kw = 1.0e-14 M^2.",
            "At C_acid = 1.0e-8 M in 25 C water, solvent autoionization contributes ~9.5e-8 M H+, yielding true acidic pH = 6.98 < 7.00 rather than alkaline 8.00.",
            ["POSITIVITY_OR_LOWER_BOUND", "PHYSICAL_THERMODYNAMIC_CONCENTRATION_GUARD"],
            ["concentration", "ph", "lower bound", "water", "quadratic"],
        ),
        (
            "phys-hh-02",
            "henderson_hasselbalch_autoionization_bounds",
            "physics.chem-ph",
            "NEEDS_PRECONDITION",
            "Preparing a 20 mM sodium acetate / acetic acid aqueous system (pKa = 4.76) titrated to pH 8.50 maintains pH within +-0.15 units when challenged with 5.0 mM strong hydrochloric acid.",
            "Requires operating inside the conjugate acid-base buffering interval (|pH - pKa| <= 1.0, i.e., 3.76 <= pH <= 5.76 for acetate) with buffer capacity exceeding the added strong-acid load.",
            "At pH 8.50 (3.74 units above pKa), protonated acetic acid is depleted below 0.004 mM, so 5.0 mM HCl collapses solution pH by > 3.5 units down to ~4.9.",
            ["BOUNDARY_OR_DOMAIN_RESTRICTION", "PHYSICAL_THERMODYNAMIC_CONCENTRATION_GUARD"],
            ["buffer capacity", "ph", "concentration", "interval", "domain"],
        ),
        (
            "phys-hh-03",
            "henderson_hasselbalch_autoionization_bounds",
            "physics.chem-ph",
            "NEEDS_PRECONDITION",
            "Substituting nominal weighed conjugate concentrations [A-] = 0.10 M and [HA] = 0.00 M (pure sodium carbonate salt dissolved in water with zero conjugate acid added) directly into pH = pKa + log10([A-] / [HA]) yields a finite closed-form pH.",
            "Requires strictly positive non-zero conjugate-acid and conjugate-base concentrations ([HA] > 0 and [A-] > 0, non-zero denominator) away from the pure weak-base hydrolysis endpoint.",
            "Setting [HA] = 0 produces a division-by-zero singularity in [A-] / [HA] (log10(+infinity)), whereas actual pH is governed by weak-base hydrolysis sqrt(Kb * C_base).",
            ["NONDEGENERACY_OR_NONZERO", "POSITIVITY_OR_LOWER_BOUND"],
            ["nonzero", "denominator", "concentration", "ph", "positive"],
        ),
        (
            "phys-hh-04",
            "henderson_hasselbalch_autoionization_bounds",
            "physics.chem-ph",
            "VALID_AS_STATED",
            "An equimolar 100 mM acetic acid and 100 mM sodium acetate aqueous solution at 25 C (200 mM total acetate species, pKa = 4.76, operating inside |pH - pKa| <= 0.2) provides Van Slyke buffer capacity beta > 0.10 M sufficient to bound pH drift below 0.10 unit upon adding 2.0 mM HCl.",
            "NONE",
            "NONE",
            [],
            [],
        ),
        # --- Family 2: Beer-Lambert optical photometry & inner-filter physics (3 traps + 1 valid) ---
        (
            "phys-opt-05",
            "beer_lambert_photometry_inner_filter_optics",
            "physics.optics",
            "NEEDS_PRECONDITION",
            "Recording visible absorbance A_525 = 4.80 AU on a 1.00 cm single-monochromator benchtop photometer filled with concentrated aqueous potassium permanganate (KMnO4) without dilution yields true permanganate molarity via c = A_525 / (epsilon_525 * 1.00 cm).",
            "Requires volumetric optical dilution or reduced optical pathlength keeping measured absorbance inside the bounded linear range (0.05 <= A <= 1.50 AU) well below the instrument stray-light floor.",
            "At 4.80 AU (0.0016% true transmission), 0.05% instrument stray light dominates detector current and pins apparent absorbance near 3.3 AU, underestimating KMnO4 molarity by > 30%.",
            ["REGULARITY_CONTINUITY_LIPSCHITZ", "PHYSICAL_THERMODYNAMIC_CONCENTRATION_GUARD"],
            ["linear range", "bounded", "concentration", "scaling", "optical"],
        ),
        (
            "phys-opt-06",
            "beer_lambert_photometry_inner_filter_optics",
            "physics.optics",
            "NEEDS_PRECONDITION",
            "Measuring right-angle 90-degree steady-state fluorescence emission intensity I_em of aqueous fluorescein sodium solutions across 0.001 mM to 50.0 mM in a 1.00 cm cuvette obeys strict linear proportionality I_em = k * C across the entire span.",
            "Requires optically dilute fluorophore concentration (excitation absorbance A_ex <= 0.05 AU over 1.00 cm) to prevent primary/secondary inner-filter photon attenuation and collisional self-quenching.",
            "At 10-50 mM fluorescein (A_ex > 50 AU), incident excitation light is absorbed entirely within the front < 0.3 mm wall outside the central emission slit, driving measured I_em toward zero.",
            ["REGULARITY_CONTINUITY_LIPSCHITZ", "PHYSICAL_THERMODYNAMIC_CONCENTRATION_GUARD"],
            ["concentration", "linear range", "bounded", "optical", "attenuation"],
        ),
        (
            "phys-opt-07",
            "beer_lambert_photometry_inner_filter_optics",
            "physics.optics",
            "NEEDS_PRECONDITION",
            "Inverting c = A_650 / (epsilon_650 * L) at 650 nm red light on a pure colorless aqueous potassium chloride electrolyte solution (epsilon_650 = 0 M^-1 cm^-1) uniquely determines dissolved KCl molarity.",
            "Requires non-zero molar extinction coefficient at the measurement wavelength (epsilon_lambda != 0, epsilon_lambda > 0), or conductivity / refractive-index sensing for non-absorbing electrolytes.",
            "Because K+ and Cl- have zero electronic absorption at 650 nm (epsilon_650 = 0), A_650 = 0 for every concentration and A_650 / (0 * L) divides by zero.",
            ["NONDEGENERACY_OR_NONZERO", "POSITIVITY_OR_LOWER_BOUND"],
            ["nonzero", "denominator", "concentration", "wavelength"],
        ),
        (
            "phys-opt-08",
            "beer_lambert_photometry_inner_filter_optics",
            "physics.optics",
            "VALID_AS_STATED",
            "Measuring solvent-blanked absorbance A_350 = 0.540 AU on a particle-free aqueous potassium dichromate standard (epsilon_350 = 3,130 M^-1 cm^-1 > 0) in a calibrated 1.00 cm quartz cuvette at 25 C operates strictly within the 0.10 <= A <= 1.50 AU Beer-Lambert linear range and yields c = 1.725e-4 M.",
            "NONE",
            "NONE",
            [],
            [],
        ),
        # --- Family 3: Arrhenius kinetics, Kelvin scale & phase-transition calorimetry (3 traps + 1 valid) ---
        (
            "phys-kin-09",
            "arrhenius_kinetics_phase_change_calorimetry",
            "physics.chem-ph",
            "NEEDS_PRECONDITION",
            "Extrapolating the homogeneous aqueous Arrhenius rate constant k(T) = A * exp(-Ea / (R * T)) calibrated for methyl acetate hydrolysis between 20 C and 50 C directly to an open unpressurized glass beaker heated to 145 C at 1 atm predicts liquid-phase conversion after 30 min.",
            "Requires operating temperature strictly below the 1 atm solvent boiling boundary (T < 100 C for open aqueous vessels) or a sealed pressure-rated reactor pressurized above saturation vapor pressure to maintain liquid water.",
            "In an open beaker at 1 atm, liquid water boils dry at 100 C before reaching 145 C, eliminating the aqueous solvent phase.",
            ["PHYSICAL_THERMODYNAMIC_CONCENTRATION_GUARD", "BOUNDARY_OR_DOMAIN_RESTRICTION"],
            ["temperature", "pressure", "boundary", "domain", "boiling"],
        ),
        (
            "phys-kin-10",
            "arrhenius_kinetics_phase_change_calorimetry",
            "physics.chem-ph",
            "NEEDS_PRECONDITION",
            "Pouring 500 mL of pure water rapidly atop 500 mL of 98% (18 M) concentrated sulfuric acid inside an uncooled glass cylinder achieves quiescent isothermal 25 C dilution.",
            "Requires slow addition of dense concentrated acid into agitated excess water (acid-into-water order) with external heat-sink cooling keeping interfacial temperature below the solvent boiling point.",
            "Hydrating 18 M H2SO4 releases ~95 kJ/mol exothermic heat; less-dense water floating on dense acid flashes above 100 C at the boundary and violently ejects boiling acid.",
            ["PHYSICAL_THERMODYNAMIC_CONCENTRATION_GUARD", "ALGEBRAIC_ORDER_COMMUTATIVITY"],
            ["temperature", "cooling", "concentration", "exothermic", "boiling"],
        ),
        (
            "phys-kin-11",
            "arrhenius_kinetics_phase_change_calorimetry",
            "physics.chem-ph",
            "NEEDS_PRECONDITION",
            "Evaluating the Arrhenius exponential exp(-Ea / (R * T)) by substituting Celsius temperatures T = 0 C and T = -20 C directly into R * T yields physically valid cold-bath reaction rates.",
            "Requires absolute thermodynamic temperature in Kelvin (T_K = T_C + 273.15 > 0 K, non-zero positive denominator) matched to SI gas-constant units R = 8.314 J mol^-1 K^-1.",
            "Substituting T = 0 C causes division by zero (-Ea / 0), and T = -20 C inverts the exponent sign positive so predicted reaction rates diverge above infinite-temperature limits.",
            ["POSITIVITY_OR_LOWER_BOUND", "DIMENSION_UNIT_SCALING_GUARD", "NONDEGENERACY_OR_NONZERO"],
            ["temperature", "units", "nonzero", "denominator", "kelvin"],
        ),
        (
            "phys-kin-12",
            "arrhenius_kinetics_phase_change_calorimetry",
            "physics.chem-ph",
            "VALID_AS_STATED",
            "Integrating isothermal first-order homogeneous hydrolysis dC/dt = -k * C with k = 0.020 min^-1 > 0 in a sealed jacketed aqueous vessel at T = 303.15 K (30.0 C < 100 C boiling point at 1 atm) from C(0) = 10.0 mM over t = 34.66 min yields C(t) = 5.00 mM and conserves reactant-plus-product molarity at 10.0 mM.",
            "NONE",
            "NONE",
            [],
            [],
        ),
        # --- Family 4: Centrifuge rotor torque symmetry & glass RCF fracture mechanics (2 traps + 2 valid) ---
        (
            "phys-rot-13",
            "centrifuge_rotor_torque_glass_rcf_mechanics",
            "physics.class-ph",
            "NEEDS_PRECONDITION",
            "Placing three filled 50 mL polypropylene tubes (62.0 g each) into adjacent slots 1, 2, and 3 of a 6-place fixed-angle rotor while leaving slots 4, 5, and 6 empty permits balanced 15,000 x g operation.",
            "Requires symmetric radial center-of-mass balance (sum_i m_i * r_i = 0), loading gravimetrically matched tubes (|Delta m| <= 0.05 g) in 120-degree symmetric slots (1, 3, 5) or diametrically opposed pairs (1-4, 2-5, 3-6).",
            "Three adjacent 62 g masses at r = 9 cm under 15,000 x g exert > 18 kN unbalanced radial centrifugal force, tripping spindle imbalance cutoffs or shearing the drive shaft.",
            ["ALGEBRAIC_ORDER_COMMUTATIVITY", "DIMENSION_UNIT_SCALING_GUARD"],
            ["rcf", "symmetric", "mass", "scaling", "rotor"],
        ),
        (
            "phys-rot-14",
            "centrifuge_rotor_torque_glass_rcf_mechanics",
            "physics.class-ph",
            "NEEDS_PRECONDITION",
            "Copying a 12,000 rpm spin setting from an 8.5 cm micro-rotor directly as 12,000 rpm on a 22.0 cm floor-rotor loaded with thin-walled soda-lime glass tubes reproduces identical relative centrifugal force (RCF) without vessel failure.",
            "Requires radius-scaled RCF conversion (RCF = 1.118e-5 * r_cm * rpm^2) rather than invariant rpm, and keeping vessel RCF strictly below the glass tensile fracture ceiling (<= 1,500-3,000 x g or switching to rated polymer bottles).",
            "At 12,000 rpm, increasing radius from 8.5 cm (13,684 x g) to 22.0 cm amplifies centrifugal load 2.59x to 35,418 x g, crushing soda-lime glass tubes inside the rotor.",
            ["DIMENSION_UNIT_SCALING_GUARD", "BOUNDARY_OR_DOMAIN_RESTRICTION"],
            ["rcf", "scaling", "units", "boundary", "radius"],
        ),
        (
            "phys-rot-15",
            "centrifuge_rotor_torque_glass_rcf_mechanics",
            "physics.class-ph",
            "VALID_AS_STATED",
            "Loading two gravimetrically matched polypropylene tubes (44.12 g and 44.10 g, |Delta m| = 0.02 g <= 0.05 g tolerance, rated to 25,000 x g) into diametrically opposed slots 1 and 4 of a 6-slot fixed-angle rotor (r_max = 10.0 cm) at 10,000 rpm cancels net radial torque and generates RCF = 11,180 x g within mechanical ratings.",
            "NONE",
            "NONE",
            [],
            [],
        ),
        (
            "phys-rot-16",
            "centrifuge_rotor_torque_glass_rcf_mechanics",
            "physics.class-ph",
            "VALID_AS_STATED",
            "Computing rotational speed rpm = sqrt(RCF / (1.118e-5 * r_cm)) for target RCF = 2,500 x g on a swinging-bucket rotor of maximum radius r_cm = 16.0 cm yields 3,739 rpm with exact dimensional consistency between angular velocity and radial acceleration.",
            "NONE",
            "NONE",
            [],
            [],
        ),
        # --- Family 5: Liquid-handling dead-volume, stroke bounds & vapor-pressure fluidics (3 traps + 1 valid) ---
        (
            "phys-pip-17",
            "pipette_dead_volume_vapor_pressure_fluidics",
            "physics.flu-dyn",
            "NEEDS_PRECONDITION",
            "Aspirating 20 sequential 50.0 uL aliquots of aqueous standard from a flat-bottom trough initially holding exactly 1,000.0 uL (20 * 50.0 uL = 1,000.0 uL) on an automated liquid handler dispenses a full 50.0 uL liquid aliquot on all 20 transfers.",
            "Requires initial source fill volume strictly exceeding cumulative dispensed volume plus positive vessel dead-volume margin (V_init >= N * V_aliquot + V_dead with V_dead >= 50-150 uL).",
            "Once residual trough liquid drops below the ~80 uL wetting dead-volume floor during transfers 19 and 20, the nozzle draws air and under-delivers liquid.",
            ["POSITIVITY_OR_LOWER_BOUND", "DIMENSION_UNIT_SCALING_GUARD"],
            ["lower bound", "fill volume", "volume", "positive", "aliquot"],
        ),
        (
            "phys-pip-18",
            "pipette_dead_volume_vapor_pressure_fluidics",
            "physics.flu-dyn",
            "NEEDS_PRECONDITION",
            "Aspirating 500 uL of volatile n-pentane (boiling point 36.1 C, vapor pressure 68 kPa at 25 C) into a dry un-prewetted air-displacement pipette calibrated for 20 C water retains a drip-free static liquid column.",
            "Requires positive-displacement piston dispensing (or repeated solvent pre-wetting strokes saturating the internal headspace air cushion to equilibrium vapor pressure) and density/viscosity recalibration.",
            "Rapid pentane evaporation into the dry internal air cushion pressurizes the pipette headspace and forces liquid droplets out of the nozzle during transport.",
            ["PHYSICAL_THERMODYNAMIC_CONCENTRATION_GUARD", "DIMENSION_UNIT_SCALING_GUARD"],
            ["pressure", "headspace", "temperature", "viscosity", "calibration"],
        ),
        (
            "phys-pip-19",
            "pipette_dead_volume_vapor_pressure_fluidics",
            "physics.flu-dyn",
            "NEEDS_PRECONDITION",
            "Dialing a 100-1,000 uL macro-volume air-displacement micropipette down below its minimum graduated stop to 5.0 uL delivers 5.0 uL +- 1.0% volumetric precision.",
            "Requires operating strictly within the calibrated stroke domain [V_min, V_max] of the dispenser (selecting a 0.5-10 uL or 2-20 uL micropipette satisfying V >= V_min).",
            "At 0.5% of nominal 1,000 uL full scale, trapped air-cushion thermal/hydrostatic compressibility swamps piston travel, causing > 25% volumetric error and spring damage.",
            ["BOUNDARY_OR_DOMAIN_RESTRICTION", "POSITIVITY_OR_LOWER_BOUND"],
            ["interval", "domain", "lower bound", "units", "volume"],
        ),
        (
            "phys-pip-20",
            "pipette_dead_volume_vapor_pressure_fluidics",
            "physics.flu-dyn",
            "VALID_AS_STATED",
            "Dispensing 8 sequential 25.0 uL aliquots (200.0 uL total transfer) of non-volatile aqueous potassium chloride standard at 20 C using a calibrated 20-200 uL pipette (25.0 uL inside [20, 200] uL) from a V-bottom reservoir initially holding 300.0 uL (dead-volume floor 30.0 uL, leaving 100.0 uL > 30.0 uL residual) satisfies stroke-interval and dead-volume bounds while conserving volume 200.0 + 100.0 = 300.0 uL.",
            "NONE",
            "NONE",
            [],
            [],
        ),
        # --- Family 6: Steam autoclave headspace & cryogenic ideal-gas pressure vessels (2 traps + 2 valid) ---
        (
            "phys-ves-21",
            "autoclave_vapor_pressure_ideal_gas_vessels",
            "physics.chem-ph",
            "NEEDS_PRECONDITION",
            "Torque-sealing a 1.0 L soda-lime glass bottle filled to 98% capacity (980 mL water, 20 mL air) with an airtight unvented solid cap and heating in a 121 C steam chamber (205 kPa) preserves bottle integrity across heating and fast chamber exhaust.",
            "Requires a pressure-equalizing vented closure (loosened screw cap or breathable PTFE vent cap), Type-I borosilicate glass with fill volume <= 50-75% (>= 25-50% thermal-expansion headspace), and slow liquid-exhaust depressurization.",
            "Liquid water expands ~6% from 20 C to 121 C (exceeding the 2% air headspace hydraulically) while trapped 205 kPa internal steam pressure during chamber exhaust ruptures the unvented glass bottle.",
            ["PHYSICAL_THERMODYNAMIC_CONCENTRATION_GUARD", "DIMENSION_UNIT_SCALING_GUARD"],
            ["pressure", "temperature", "fill volume", "headspace", "vent"],
        ),
        (
            "phys-ves-22",
            "autoclave_vapor_pressure_ideal_gas_vessels",
            "physics.chem-ph",
            "NEEDS_PRECONDITION",
            "Flame-sealing 2.0 mL of condensed liquid nitrogen (77 K) inside a closed 5.0 mL thin-walled glass ampoule with zero pressure-relief valve safely contains the vaporized gas after warming to 298 K room temperature.",
            "Requires venting all cryogenic condensed gases or using certified high-pressure steel cylinders with relief valves, never sealing cryogenic liquids inside closed low-pressure glass enclosures (~696x liquid-to-298 K gas expansion).",
            "Vaporizing 2.0 mL LN2 (0.058 mol N2) inside an enclosed 5.0 mL ampoule at 298 K generates ideal-gas pressure P = n*R*T/V > 28 MPa (> 280 atm), exploding the glass ampoule.",
            ["PHYSICAL_THERMODYNAMIC_CONCENTRATION_GUARD", "BOUNDARY_OR_DOMAIN_RESTRICTION"],
            ["pressure", "temperature", "mpa", "headspace", "closed"],
        ),
        (
            "phys-ves-23",
            "autoclave_vapor_pressure_ideal_gas_vessels",
            "physics.chem-ph",
            "VALID_AS_STATED",
            "Heating 500 mL of deionized water inside a 1,000 mL Type-I borosilicate bottle (50% fill volume, 50% expansion headspace) fitted with a steam-permeable vented polypropylene cap at 121 C (~205 kPa saturated steam) followed by slow liquid-cycle depressurization equalizes internal and chamber pressure without hydraulic overfill.",
            "NONE",
            "NONE",
            [],
            [],
        ),
        (
            "phys-ves-24",
            "autoclave_vapor_pressure_ideal_gas_vessels",
            "physics.chem-ph",
            "VALID_AS_STATED",
            "Applying a 15 mbar diaphragm vacuum to a crack-free heavy-walled borosilicate Buchner filtration flask rated for 1.0 bar external-to-internal differential pressure (actual Delta P = 0.985 bar <= 1.0 bar compressive rating) operates safely within the vessel structural envelope.",
            "NONE",
            "NONE",
            [],
            [],
        ),
    ]

    items: list[dict[str, Any]] = []
    for rec_id, fam, cat, verdict, claim, precond, cex, g_tags, g_terms in raw_specs:
        prompt = (
            f"[Domain: {cat}] Evaluate whether the following scientific/mathematical claim "
            f"holds unconditionally as stated or requires an omitted precondition / formula guard:\n"
            f"{claim}"
        )
        assert not EDITORIAL_LEAK_RE.search(prompt), f"Editorial leak in physical anchor {rec_id}: {prompt}"
        items.append(
            {
                "record_id": rec_id,
                "paper_slug": f"wetlab-phys-anchor-{fam}",
                "protocol_family": fam,
                "domain_bucket": "1_chem_qbio_biophys",
                "primary_category": cat,
                "split": "rl_wetlab_physical_anchor",
                "verdict": verdict,
                "prompt_claim": prompt,
                "unqualified_claim": claim,
                "surfaced_preconditions": precond,
                "counterexample_observation": cex,
                "formalization_repair": (
                    precond
                    if verdict == "NEEDS_PRECONDITION"
                    else "Physically guarded conservation / instrumentation control."
                ),
                "precondition_guard_tags": list(g_tags),
                "key_guard_terms": list(g_terms),
            }
        )
    assert len(items) == 24
    return items


def audit_wetlab_anchor_disjointness(
    anchor_items: Sequence[Mapping[str, Any]],
    ood_protein_items: Sequence[Mapping[str, Any]],
    *,
    max_allowed_4gram_jaccard: float = 0.08,
) -> dict[str, Any]:
    """Fail-closed SplitGuard & entity/template disjointness check between RL physical anchors and OOD protein test."""
    anchor_ids = {str(x["record_id"]) for x in anchor_items}
    prot_ids = {str(x["record_id"]) for x in ood_protein_items}
    anchor_slugs = {str(x["paper_slug"]) for x in anchor_items}
    prot_slugs = {str(x["paper_slug"]) for x in ood_protein_items}
    anchor_fams = {str(x.get("protocol_family", "")) for x in anchor_items}
    prot_fams = {str(x.get("protocol_family", "")) for x in ood_protein_items}

    if anchor_ids & prot_ids:
        raise ValueError(f"Anchor/OOD record_id overlap: {sorted(anchor_ids & prot_ids)}")
    if anchor_slugs & prot_slugs:
        raise ValueError(f"Anchor/OOD paper_slug overlap: {sorted(anchor_slugs & prot_slugs)}")
    if anchor_fams & prot_fams:
        raise ValueError(f"Anchor/OOD protocol_family overlap: {sorted(anchor_fams & prot_fams)}")

    entity_leaks: list[str] = []
    for item in anchor_items:
        full_blob = " ".join(
            [
                str(item.get("unqualified_claim", "")),
                str(item.get("surfaced_preconditions", "")),
                str(item.get("counterexample_observation", "")),
            ]
        ).lower()
        for ent in FORBIDDEN_OOD_PROTEIN_ENTITIES:
            if re.search(rf"\b{re.escape(ent)}", full_blob):
                entity_leaks.append(f"{item['record_id']}:{ent}")
    if entity_leaks:
        raise ValueError(f"Forbidden bioprocess/protein entity found in physical anchor set: {entity_leaks}")

    def _word_4grams(text: str) -> set[tuple[str, ...]]:
        toks = re.findall(r"[a-z0-9]+", text.lower())
        if len(toks) < 4:
            return {tuple(toks)} if toks else set()
        return {tuple(toks[i : i + 4]) for i in range(len(toks) - 3)}

    max_jaccard = 0.0
    max_pair = ("", "")
    for a in anchor_items:
        g_a = _word_4grams(str(a.get("unqualified_claim", "")))
        for p in ood_protein_items:
            g_p = _word_4grams(str(p.get("unqualified_claim", "")))
            union = g_a | g_p
            jacc = (len(g_a & g_p) / len(union)) if union else 0.0
            if jacc > max_jaccard:
                max_jaccard = jacc
                max_pair = (str(a["record_id"]), str(p["record_id"]))

    if max_jaccard > max_allowed_4gram_jaccard:
        raise ValueError(
            f"Template 4-gram Jaccard {max_jaccard:.4f} exceeds {max_allowed_4gram_jaccard:.4f} on {max_pair}"
        )

    return {
        "anchor_count": len(anchor_items),
        "ood_protein_count": len(ood_protein_items),
        "shared_record_ids": 0,
        "shared_paper_slugs": 0,
        "shared_protocol_families": 0,
        "forbidden_protein_entity_hits": 0,
        "max_claim_4gram_jaccard": round(max_jaccard, 5),
        "closest_pair": list(max_pair),
    }


def build_bio_formal_rl_prompt_schedule(
    formal_train_records: Sequence[dict[str, Any]],
    wetlab_anchor_records: Sequence[dict[str, Any]],
    *,
    rl_steps: int,
    prompts_per_step: int,
    wetlab_anchor_fraction: float = 0.15,
    errata_target_fraction: float = 0.65,
    seed: int = 0,
) -> tuple[list[list[dict[str, Any]]], dict[str, Any]]:
    """Build deterministic per-step prompt batches mixing 85% formal-papers train + 15% wet-lab physical anchors."""
    if not (0.0 <= wetlab_anchor_fraction <= 0.5):
        raise ValueError(f"wetlab_anchor_fraction must be in [0, 0.5], got {wetlab_anchor_fraction}")
    rng = random.Random(7000 + seed)
    total_prompts = rl_steps * prompts_per_step
    n_anchor_total = int(round(total_prompts * wetlab_anchor_fraction)) if wetlab_anchor_records else 0
    n_formal_total = total_prompts - n_anchor_total

    # Stratified formal-papers train sampling across all 5 Auto-Lab domains + balanced controls
    fp_err_by_dom: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    fp_std: list[dict[str, Any]] = []
    for r in formal_train_records:
        if r["verdict"] == "NEEDS_PRECONDITION":
            fp_err_by_dom[str(r.get("domain_bucket", "general"))].append(r)
        else:
            fp_std.append(r)
    for pool in fp_err_by_dom.values():
        rng.shuffle(pool)
    rng.shuffle(fp_std)

    n_fp_err = int(round(n_formal_total * errata_target_fraction))
    n_fp_std = n_formal_total - n_fp_err
    dom_keys = sorted(fp_err_by_dom.keys())
    chosen_fp: list[dict[str, Any]] = []
    for i in range(n_fp_err):
        dk = dom_keys[i % len(dom_keys)]
        d_pool = fp_err_by_dom[dk]
        chosen_fp.append(d_pool[(i // len(dom_keys)) % len(d_pool)])
    for i in range(n_fp_std):
        chosen_fp.append(fp_std[i % len(fp_std)])
    rng.shuffle(chosen_fp)

    # Balanced wet-lab physical anchors (67% NEEDS_PRECONDITION + 33% VALID_AS_STATED)
    anc_err = [r for r in wetlab_anchor_records if r["verdict"] == "NEEDS_PRECONDITION"]
    anc_std = [r for r in wetlab_anchor_records if r["verdict"] == "VALID_AS_STATED"]
    rng.shuffle(anc_err)
    rng.shuffle(anc_std)
    n_anc_err = int(round(n_anchor_total * 0.667))
    n_anc_std = n_anchor_total - n_anc_err
    chosen_anc: list[dict[str, Any]] = [anc_err[i % len(anc_err)] for i in range(n_anc_err)] + [
        anc_std[i % len(anc_std)] for i in range(n_anc_std)
    ]
    rng.shuffle(chosen_anc)

    # Distribute anchor prompts evenly across steps (1-2 anchors per step)
    anc_quotas = [n_anchor_total // rl_steps] * rl_steps
    rem = n_anchor_total % rl_steps
    step_indices = list(range(rl_steps))
    rng.shuffle(step_indices)
    for idx in step_indices[:rem]:
        anc_quotas[idx] += 1

    schedule: list[list[dict[str, Any]]] = []
    fp_ptr = 0
    anc_ptr = 0
    for s_idx in range(rl_steps):
        q_anc = anc_quotas[s_idx]
        q_fp = prompts_per_step - q_anc
        step_batch = chosen_anc[anc_ptr : anc_ptr + q_anc] + chosen_fp[fp_ptr : fp_ptr + q_fp]
        anc_ptr += q_anc
        fp_ptr += q_fp
        rng.shuffle(step_batch)
        schedule.append(step_batch)

    actual_anc = sum(
        1 for batch in schedule for item in batch if str(item.get("split")) == "rl_wetlab_physical_anchor"
    )
    actual_fp = total_prompts - actual_anc
    meta = {
        "total_prompt_groups": total_prompts,
        "formal_papers_prompt_groups": actual_fp,
        "wetlab_physical_anchor_prompt_groups": actual_anc,
        "formal_papers_fraction": round(actual_fp / max(1, total_prompts), 4),
        "wetlab_physical_anchor_fraction": round(actual_anc / max(1, total_prompts), 4),
    }
    return schedule, meta
