"""Fear, fragility, and risk-aversion metrics for chess positions and moves."""

from __future__ import annotations

import chess

from .config import HumanFishConfig

_PIECE_VALUES: dict[chess.PieceType, float] = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.0,
    chess.BISHOP: 3.1,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 0.0,
}


def compute_margin_fragility(candidate_wdls: list[float], move_wdl: float) -> float:
    """Measure how 'narrow' / tightrope a move's position is.

    A high value means only one move holds the evaluation and alternative
    replies fall off a cliff. Scaled to [0, 1].
    """
    if len(candidate_wdls) < 2:
        return 0.0
    ordered = sorted(candidate_wdls, reverse=True)
    best = ordered[0]
    second = ordered[1]
    gap = max(0.0, best - second)
    # Only penalize moves close to the top tightrope line or worse
    proximity = 1.0 - min(1.0, abs(best - move_wdl) / 0.25)
    # A 0.25 WDL gap between #1 and #2 is already a sharp "only move"
    return min(1.0, (gap / 0.25) * (0.5 + 0.5 * proximity))


def compute_horizon_fear(shallow_wdl: float, deep_wdl: float) -> float:
    """Penalize moves whose goodness only appears at deep search ('seeing ghosts').

    If a move looks scary at shallow depth (shallow_wdl << deep_wdl), humans
    often reject it out of fear of miscalculation even if it is objectively sound.
    Scaled to [0, 1].
    """
    optimism_gap = max(0.0, deep_wdl - shallow_wdl)
    return min(1.0, optimism_gap / 0.30)


def compute_position_tension(board: chess.Board, perspective: chess.Color) -> float:
    """Estimate asymmetric danger/tension from `perspective`'s point of view.

    Focuses on *own* king exposure, hanging pieces, and opponent attack load
    so that fear pushes the engine toward safer, more solid positions.
    Scaled to [0, 1].
    """
    own_king = board.king(perspective)
    opponent = not perspective

    king_pressure = 0.0
    if own_king is not None:
        king_file = chess.square_file(own_king)
        king_rank = chess.square_rank(own_king)
        attacked_ring = 0
        for df in (-1, 0, 1):
            for dr in (-1, 0, 1):
                if df == 0 and dr == 0:
                    continue
                nf, nr = king_file + df, king_rank + dr
                if 0 <= nf < 8 and 0 <= nr < 8:
                    sq = chess.square(nf, nr)
                    if board.is_attacked_by(opponent, sq):
                        attacked_ring += 1
        king_pressure = min(1.0, attacked_ring / 5.0)
        if board.is_check() and board.turn == perspective:
            king_pressure = min(1.0, king_pressure + 0.35)

    hanging_value = 0.0
    for sq, piece in board.piece_map().items():
        if piece.color != perspective or piece.piece_type == chess.KING:
            continue
        attackers = len(board.attackers(opponent, sq))
        defenders = len(board.attackers(perspective, sq))
        if attackers > defenders:
            hanging_value += _PIECE_VALUES[piece.piece_type]
        elif attackers > 0 and attackers == defenders:
            hanging_value += 0.25 * _PIECE_VALUES[piece.piece_type]
    hanging_norm = min(1.0, hanging_value / 8.0)

    # Extra tension when queens remain on the board
    queens_bonus = 0.15 if (board.pieces(chess.QUEEN, perspective) and board.pieces(chess.QUEEN, opponent)) else 0.0

    return min(1.0, 0.45 * king_pressure + 0.40 * hanging_norm + queens_bonus)


def compute_move_fear(
    board: chess.Board,
    move: chess.Move,
    shallow_wdl: float,
    deep_wdl: float,
    all_deep_wdls: list[float],
    config: HumanFishConfig,
) -> float:
    """Compute composite fear penalty in [0, 1] for playing `move`."""
    perspective = board.turn
    after = board.copy(stack=False)
    after.push(move)

    margin_fear = compute_margin_fragility(all_deep_wdls, deep_wdl)
    horizon_fear = compute_horizon_fear(shallow_wdl, deep_wdl)
    tension_fear = compute_position_tension(after, perspective)

    total_weight = (
        config.fear_margin_weight
        + config.fear_horizon_weight
        + config.fear_tension_weight
    )
    if total_weight <= 0:
        return 0.0

    raw = (
        config.fear_margin_weight * margin_fear
        + config.fear_horizon_weight * horizon_fear
        + config.fear_tension_weight * tension_fear
    ) / total_weight
    return max(0.0, min(1.0, raw))
