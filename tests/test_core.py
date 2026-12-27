"""Unit tests for HumanFish core logic (no Stockfish binary required)."""

from __future__ import annotations

import random

import chess

from humanfish.config import config_for_elo
from humanfish.fear import (
    compute_horizon_fear,
    compute_margin_fragility,
    compute_position_tension,
)
from humanfish.policy import HeuristicNaturalPrior
from humanfish.scoring import (
    CandidateEval,
    cp_to_wdl_expected,
    effective_temperature,
    estimate_think_time,
    sample_move,
    score_candidates,
)
from humanfish.uci import apply_option, parse_position, parse_setoption


def test_cp_to_wdl_expected_monotonic_and_bounded() -> None:
    assert abs(cp_to_wdl_expected(0) - 0.5) < 1e-6
    assert cp_to_wdl_expected(200) > cp_to_wdl_expected(50) > 0.5
    assert cp_to_wdl_expected(-200) < cp_to_wdl_expected(-50) < 0.5
    assert cp_to_wdl_expected(0, mate_in=3) > 0.99
    assert cp_to_wdl_expected(0, mate_in=-2) < 0.01


def test_margin_fragility_flags_narrow_only_move() -> None:
    flat_scores = [0.55, 0.54, 0.53]
    narrow_scores = [0.75, 0.35, 0.30]
    assert compute_margin_fragility(narrow_scores, 0.75) > compute_margin_fragility(flat_scores, 0.55)
    assert compute_margin_fragility([0.5], 0.5) == 0.0


def test_horizon_fear_penalizes_deep_only_optimism() -> None:
    assert compute_horizon_fear(shallow_wdl=0.40, deep_wdl=0.70) > 0.8
    assert compute_horizon_fear(shallow_wdl=0.65, deep_wdl=0.60) == 0.0


def test_position_tension_higher_when_king_exposed() -> None:
    quiet = chess.Board()
    exposed = chess.Board("4k3/8/8/8/4q3/8/4K3/8 w - - 0 1")
    assert compute_position_tension(exposed, chess.WHITE) > compute_position_tension(quiet, chess.WHITE)


def test_heuristic_prior_prefers_recapture() -> None:
    board = chess.Board()
    for uci in ("e2e4", "d7d5", "e4d5"):
        board.push_uci(uci)
    prior = HeuristicNaturalPrior()
    moves = list(board.legal_moves)
    probs = prior.score_moves(board, moves)
    assert abs(sum(probs.values()) - 1.0) < 1e-6
    recapture = chess.Move.from_uci("d8d5")
    edge_pawn = chess.Move.from_uci("a7a6")
    assert probs[recapture] > probs[edge_pawn]


def test_fear_and_prior_shift_move_ranking() -> None:
    board = chess.Board()
    safe = chess.Move.from_uci("e2e4")
    weird = chess.Move.from_uci("h2h4")
    candidates = [
        # Weird move looks slightly better objectively at deep depth,
        # but scary at shallow depth (horizon gap)
        CandidateEval(move=weird, deep_cp=45, shallow_cp=-90),
        CandidateEval(move=safe, deep_cp=30, shallow_cp=28),
    ]
    prior = HeuristicNaturalPrior()

    pure_sf = config_for_elo(2600, beta_natural=0.0, gamma_fear=0.0, alpha_wdl=10.0)
    humanish = config_for_elo(1500, beta_natural=1.2, gamma_fear=1.5, alpha_wdl=3.0)

    sf_ranked = score_candidates(board, candidates, prior, pure_sf)
    hf_ranked = score_candidates(board, candidates, prior, humanish)

    assert sf_ranked[0].move == weird
    assert hf_ranked[0].move == safe


def test_sample_move_and_time_pressure() -> None:
    board = chess.Board()
    candidates = [
        CandidateEval(move=chess.Move.from_uci("e2e4"), deep_cp=35, shallow_cp=30),
        CandidateEval(move=chess.Move.from_uci("d2d4"), deep_cp=30, shallow_cp=28),
    ]
    cfg = config_for_elo(1500, seed=42)
    scored = score_candidates(board, candidates, HeuristicNaturalPrior(), cfg)
    chosen = sample_move(scored, cfg, clock_remaining_s=10.0, rng=random.Random(42))
    assert chosen.move in {c.move for c in candidates}
    assert effective_temperature(scored, cfg, clock_remaining_s=5.0) > effective_temperature(
        scored, cfg, clock_remaining_s=300.0
    )
    think_s = estimate_think_time(board, scored, chosen, clock_remaining_s=10.0, rng=random.Random(42))
    assert 0.3 <= think_s <= 1.2


def test_uci_parsers_and_options() -> None:
    board = parse_position(["startpos", "moves", "e2e4", "e7e5"])
    assert board.fen().startswith("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR")
    parsed = parse_setoption("setoption name FearWeight value 1.25")
    assert parsed == ("FearWeight", "1.25")
    cfg = apply_option(config_for_elo(1500), "FearWeight", "1.25")
    assert cfg.gamma_fear == 1.25
