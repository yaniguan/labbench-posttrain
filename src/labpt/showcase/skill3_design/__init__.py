"""Skill 3: closed-loop experiment design on closed-form physical-chemistry landscapes."""

from .baselines import gp_ei_baseline, naive_grid_baseline, repeat_incumbent_baseline
from .closed_loop import run_closed_loop
from .generator import SEED_RANGES, generate_skill3_item, split_seed
from .landscapes import (
    ElectrolyteLandscape,
    Factor,
    IndicatorAssayLandscape,
    Landscape,
    landscape_from_item,
    make_landscape,
)
from .teacher import public_item, solve_teacher
from .verifier import verify_skill3

__all__ = [
    "ElectrolyteLandscape",
    "Factor",
    "IndicatorAssayLandscape",
    "Landscape",
    "SEED_RANGES",
    "generate_skill3_item",
    "gp_ei_baseline",
    "landscape_from_item",
    "make_landscape",
    "naive_grid_baseline",
    "public_item",
    "repeat_incumbent_baseline",
    "run_closed_loop",
    "solve_teacher",
    "split_seed",
    "verify_skill3",
]
