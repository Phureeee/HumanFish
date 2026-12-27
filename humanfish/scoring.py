"""Core HumanFish decision scoring, softmax sampling, and think-time pacing."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Sequence

import chess

from .config import HumanFishConfig
from .fear import compute_move_fear
from .policy import MovePrior

_EPS = 1e-6


def cp_to_wdl_expected(cp: float, mate_in: int | None = None) -> float:
    """Convert centipawns (or mate distance) into expected score in [0, 1].

    Uses a smooth logistic curve similar to Stockfish's WDL mapping so large
    material advantages compress naturally (just like human perception).
    """
    if mate_in is not None:
        if mate_in > 0:
            return 1.0 - min(0.01, 0.0005 * mate_in)
        if mate_in < 0:
            return min(0.01, 0.0005 * abs(mate_in))
        return 0.5
    # 1 / (1 + 10^(-cp/400)) is the standard Elo/WDL expectation curve
    clamped = max(-4000.0, min(4000.0, cp))
    return 1.0 / (1.0 + math.pow(10.0, -clamped / 400.0))


@dataclass(frozen=True)
class CandidateEval:
    """Objective Stockfish evaluations for one root candidate move."""

    move: chess.Move
    deep_cp: float
    shallow_cp: float
    deep_mate: int | None = None
    shallow_mate: int | None = None
    deep_wdl: float | None = None
    shallow_wdl: float | None = None

    @property
    def resolved_deep_wdl(self) -> float:
        if self.deep_wdl is not None:
            return self.deep_wdl
        return cp_to_wdl_expected(self.deep_cp, self.deep_mate)

    @property
    def resolved_shallow_wdl(self) -> float:
        if self.shallow_wdl is not None:
            return self.shallow_wdl
        return cp_to_wdl_expected(self.shallow_cp, self.shallow_mate)


@dataclass(frozen=True)
class ScoredMove:
    """Combined objective + human-prior + fear score for a candidate move."""

    move: chess.Move
    total_score: float
    deep_wdl: float
    shallow_wdl: float
    human_prob: float
    fear: float
    deep_cp: float


def score_candidates(
    board: chess.Board,
    candidates: Sequence[CandidateEval],
    prior: MovePrior,
    config: HumanFishConfig,
) -> list[ScoredMove]:
    """Score candidate moves using:

    Score(m) = alpha_wdl * WDL(m) + beta_natural * log P_human(m|s) - gamma_fear * Fear(m)
    """
    if not candidates:
        return []

    moves = [c.move for c in candidates]
    probs = prior.score_moves(board, moves)
    all_deep_wdls = [c.resolved_deep_wdl for c in candidates]

    scored: list[ScoredMove] = []
    for c in candidates:
        d_wdl = c.resolved_deep_wdl
        s_wdl = c.resolved_shallow_wdl
        p_human = max(_EPS, probs.get(c.move, _EPS))
        fear = compute_move_fear(board, c.move, s_wdl, d_wdl, all_deep_wdls, config)

        total = (
            config.alpha_wdl * d_wdl
            + config.beta_natural * math.log(p_human)
            - config.gamma_fear * fear
        )
        scored.append(
            ScoredMove(
                move=c.move,
                total_score=total,
                deep_wdl=d_wdl,
                shallow_wdl=s_wdl,
                human_prob=p_human,
                fear=fear,
                deep_cp=c.deep_cp,
            )
        )

    scored.sort(key=lambda item: item.total_score, reverse=True)
    return scored


def effective_temperature(
    scored: Sequence[ScoredMove],
    config: HumanFishConfig,
    clock_remaining_s: float | None = None,
) -> float:
    """Scale sampling temperature by position complexity and time pressure."""
    temp = max(0.01, config.temperature)
    if scored:
        mean_fear = sum(s.fear for s in scored) / len(scored)
        temp += config.complexity_temp_scale * mean_fear
    if clock_remaining_s is not None and clock_remaining_s < config.time_pressure_threshold_s:
        ratio = max(0.0, 1.0 - clock_remaining_s / max(1.0, config.time_pressure_threshold_s))
        temp += config.time_pressure_temp_boost * ratio
    return temp


def sample_move(
    scored: Sequence[ScoredMove],
    config: HumanFishConfig,
    clock_remaining_s: float | None = None,
    rng: random.Random | None = None,
) -> ScoredMove:
    """Sample a move using temperature-scaled softmax over `total_score`."""
    if not scored:
        raise ValueError("Cannot sample from an empty list of scored moves.")
    if len(scored) == 1:
        return scored[0]

    temp = effective_temperature(scored, config, clock_remaining_s)
    peak = max(s.total_score for s in scored)
    weights = [math.exp((s.total_score - peak) / temp) for s in scored]
    total_w = sum(weights)
    gen = rng if rng is not None else random.Random(config.seed)
    pick = gen.random() * total_w
    acc = 0.0
    for item, weight in zip(scored, weights):
        acc += weight
        if pick <= acc:
            return item
    return scored[-1]


def estimate_think_time(
    board: chess.Board,
    scored: Sequence[ScoredMove],
    chosen: ScoredMove,
    clock_remaining_s: float | None = None,
    rng: random.Random | None = None,
) -> float:
    """Estimate a human-like think time in seconds for the chosen move.

    Produces quick recaptures / opening moves and longer pauses on high-fear
    or tactically tense middlegame decisions.
    """
    gen = rng if rng is not None else random
    last_move = board.move_stack[-1] if board.move_stack else None

    if len(scored) <= 1:
        return 0.25

    # Fast recapture
    if last_move is not None and chosen.move.to_square == last_move.to_square and board.is_capture(chosen.move):
        base = 0.9
    elif board.fullmove_number <= 5:
        base = 1.1
    else:
        spread = max(s.deep_wdl for s in scored) - min(s.deep_wdl for s in scored)
        base = 2.0 + 6.5 * chosen.fear + 4.0 * spread

    # Add human jitter
    think_s = max(0.3, base * gen.uniform(0.7, 1.35))

    if clock_remaining_s is not None:
        cap = max(0.3, clock_remaining_s * 0.12)
        think_s = min(think_s, cap)

    return think_s
