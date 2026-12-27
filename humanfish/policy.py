"""Pluggable human move-policy priors (data-learned baseline + Maia ONNX adapter)."""

from __future__ import annotations

from abc import ABC, abstractmethod
import math
from typing import Sequence

import chess

_CENTER = {chess.E4, chess.D4, chess.E5, chess.D5}
_EXTENDED_CENTER = {
    chess.C3, chess.D3, chess.E3, chess.F3,
    chess.C4, chess.F4, chess.C5, chess.F5,
    chess.C6, chess.D6, chess.E6, chess.F6,
}
_PIECE_VAL = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.0,
    chess.BISHOP: 3.1,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 0.0,
}


def _softmax_dict(logits: dict[chess.Move, float]) -> dict[chess.Move, float]:
    if not logits:
        return {}
    peak = max(logits.values())
    exps = {m: math.exp(v - peak) for m, v in logits.items()}
    total = sum(exps.values()) or 1.0
    return {m: e / total for m, e in exps.items()}


def _opp_pawn_attack_mask(board: chess.Board) -> int:
    opp = not board.turn
    pawns = int(board.pieces(chess.PAWN, opp))
    if opp == chess.WHITE:
        left = (pawns & ~int(chess.BB_FILE_A)) << 7
        right = (pawns & ~int(chess.BB_FILE_H)) << 9
    else:
        left = (pawns & ~int(chess.BB_FILE_A)) >> 9
        right = (pawns & ~int(chess.BB_FILE_H)) >> 7
    return (left | right) & ((1 << 64) - 1)


class MovePrior(ABC):
    """Assigns human-likeness probabilities P_human(m | s) to candidate moves."""

    @abstractmethod
    def score_moves(
        self,
        board: chess.Board,
        moves: Sequence[chess.Move],
    ) -> dict[chess.Move, float]:
        """Return a probability distribution over `moves` summing to 1.0."""


class HeuristicNaturalPrior(MovePrior):
    """Zero-dependency logistic prior fitted on n=3,109 disjoint Lichess human positions.

    Features match the C++ implementation in `patches/humanfish.patch`:
    recapture, capture + MVV-LVA gain, check, castling, promotion, attacked-piece
    escape, center/extended center, opening development, backward retreat,
    locality near last move, opponent pawn attack avoidance, and king-approach.
    """

    def score_moves(
        self,
        board: chess.Board,
        moves: Sequence[chess.Move],
    ) -> dict[chess.Move, float]:
        if not moves:
            return {}

        last_move = board.move_stack[-1] if board.move_stack else None
        is_opening = board.fullmove_number <= 12
        forward = 1 if board.turn == chess.WHITE else -1
        us = board.turn
        opp = not us
        opp_pawn_atk = _opp_pawn_attack_mask(board)
        opp_king = board.king(opp)

        logits: dict[chess.Move, float] = {}
        for move in moves:
            piece = board.piece_at(move.from_square)
            if piece is None:
                logits[move] = 0.0
                continue

            score = 0.0
            pt = piece.piece_type
            from_rank = chess.square_rank(move.from_square)
            to_rank = chess.square_rank(move.to_square)
            rank_delta = (to_rank - from_rank) * forward
            is_cap = board.is_capture(move)

            if last_move is not None and move.to_square == last_move.to_square and is_cap:
                score += 1.174

            if is_cap:
                score += 1.480
                cap_piece = board.piece_at(move.to_square)
                if cap_piece is not None:
                    cap_gain = max(
                        -1.0,
                        min(1.0, (_PIECE_VAL[cap_piece.piece_type] - 0.5 * _PIECE_VAL[pt]) / 9.0),
                    )
                else:
                    cap_gain = 0.10
                score += 3.879 * cap_gain

            if board.gives_check(move):
                score += 0.710
            if board.is_castling(move):
                score += 2.949
            if move.promotion is not None:
                score += 0.379

            if pt != chess.KING and board.is_attacked_by(opp, move.from_square):
                p_norm = min(1.0, _PIECE_VAL[pt] / 5.0)
                if not board.is_attacked_by(opp, move.to_square):
                    score += 2.665 * p_norm
                elif len(board.attackers(us, move.to_square)) >= len(board.attackers(opp, move.to_square)):
                    score += 2.665 * 0.35 * p_norm

            if move.to_square in _CENTER:
                score += 0.696
            elif move.to_square in _EXTENDED_CENTER:
                score += 0.613

            if is_opening and pt in (chess.KNIGHT, chess.BISHOP):
                back_rank = 0 if us == chess.WHITE else 7
                if from_rank == back_rank and rank_delta > 0:
                    score += 1.146

            if rank_delta < 0 and not is_cap and pt != chess.PAWN:
                score -= 0.466

            if last_move is not None and chess.square_distance(move.to_square, last_move.to_square) <= 2:
                score += 0.464

            if (opp_pawn_atk >> move.to_square) & 1:
                score -= 1.277

            if opp_king is not None and pt != chess.KING:
                if chess.square_distance(move.to_square, opp_king) < chess.square_distance(move.from_square, opp_king):
                    score += 0.289

            logits[move] = score

        return _softmax_dict(logits)


class MaiaOnnxPrior(MovePrior):
    """Adapter for Maia / Maia-2 ONNX human move-prediction models.

    Requires optional dependencies: `pip install humanfish[maia]`.
    Plug in your board encoder and move-index mapping matching the checkpoint
    you export (e.g., Maia-1100 through Maia-1900 or Maia-2).
    """

    def __init__(self, model_path: str, target_elo: int = 1500) -> None:
        self.model_path = model_path
        self.target_elo = target_elo
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "MaiaOnnxPrior requires onnxruntime. Install with `pip install humanfish[maia]`."
            ) from exc
        self._session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])

    def encode_board(self, board: chess.Board) -> object:
        raise NotImplementedError(
            "Override `encode_board()` to match your Maia / Maia-2 ONNX input tensor shape."
        )

    def decode_policy(self, outputs: object, moves: Sequence[chess.Move]) -> dict[chess.Move, float]:
        raise NotImplementedError(
            "Override `decode_policy()` to map ONNX policy logits onto legal `chess.Move` objects."
        )

    def score_moves(
        self,
        board: chess.Board,
        moves: Sequence[chess.Move],
    ) -> dict[chess.Move, float]:
        tensor = self.encode_board(board)
        input_name = self._session.get_inputs()[0].name
        outputs = self._session.run(None, {input_name: tensor})
        return self.decode_policy(outputs, moves)
