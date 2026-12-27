"""HumanFish: human-like chess move selection research prototype."""

from .config import HumanFishConfig, PRESETS, config_for_elo
from .fear import (
    compute_horizon_fear,
    compute_margin_fragility,
    compute_move_fear,
    compute_position_tension,
)
from .policy import HeuristicNaturalPrior, MaiaOnnxPrior, MovePrior
from .scoring import (
    CandidateEval,
    ScoredMove,
    cp_to_wdl_expected,
    estimate_think_time,
    sample_move,
    score_candidates,
)

__all__ = [
    "CandidateEval",
    "HeuristicNaturalPrior",
    "HumanFishConfig",
    "MaiaOnnxPrior",
    "MovePrior",
    "PRESETS",
    "ScoredMove",
    "compute_horizon_fear",
    "compute_margin_fragility",
    "compute_move_fear",
    "compute_position_tension",
    "config_for_elo",
    "cp_to_wdl_expected",
    "estimate_think_time",
    "sample_move",
    "score_candidates",
]
