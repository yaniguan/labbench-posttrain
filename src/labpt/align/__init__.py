"""Source-to-IR alignment checker for protocol IRs.

Cascade: deterministic span alignment -> small verifier -> frontier
adjudicator (disagreements only). See docs/align/DESIGN.md.
"""
from .adjudicate import adjudicate
from .align import (Alignment, AlignmentScore, CoverageReport, OrderReport, Pair, VacuityReport, Verdict, align,
                    deterministic_pair_label, evaluate_deterministic_pairs, parse_rendered_step,
                    alignment_score, check_order, check_vacuity, coverage_report, steps_conflict, verify_pair)
from .defaults import DEFAULTS_V1, DEFAULTS_VERSION, lookup_default
from .holes import (Abstain, Assumption, DefaultTableEntry, Hole, HumanConfirm, SensorCheck, propose_completions,
                    provenance_ok)
from .ir import AlignIR, IRStep, build_ir, from_actions, from_dict, from_protocol_dag_dict, segment_source
from .mutations import MUTATION_TYPES, mutate
from .reward import RewardBreakdown, aligned_reward, protoir_reward
from .spans import Span, extract_spans

__all__ = [
    "Abstain", "AlignIR", "Alignment", "AlignmentScore", "Assumption", "CoverageReport", "DEFAULTS_V1",
    "DEFAULTS_VERSION", "DefaultTableEntry", "Hole", "HumanConfirm", "IRStep", "MUTATION_TYPES", "OrderReport",
    "Pair", "RewardBreakdown", "SensorCheck", "Span", "VacuityReport", "Verdict", "adjudicate", "align",
    "aligned_reward", "alignment_score", "build_ir", "check_order", "check_vacuity", "coverage_report",
    "deterministic_pair_label", "evaluate_deterministic_pairs", "extract_spans", "from_actions", "from_dict", "from_protocol_dag_dict", "lookup_default", "mutate", "parse_rendered_step",
    "propose_completions", "protoir_reward", "provenance_ok", "segment_source", "steps_conflict", "verify_pair",
]
