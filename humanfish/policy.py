"""Pluggable human move-policy priors (heuristic baseline + Maia ONNX adapter)."""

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


def _softmax_dict(logits: dict[chess.Move, float]) -> dict[chess.Move, float]:
    if not logits:
        return {}
    peak = max(logits.values())
    exps = {m: math.exp(v - peak) for m, v in logits.items()}
    total = sum(exps.values()) or 1.0
    return {m: e / total for m, e in exps.items()}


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
    """Zero-dependency baseline approximating human 'natural move' biases.

    Models common human instincts:
    - recapturing the piece that just moved
    - developing minor pieces & castling early
    - central pawn/piece activity
    - checks & safe captures
    - tunnel vision (moves near the opponent's last move)
    - slight penalty against non-obvious backward retreats & edge-pawn pushes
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

        logits: dict[chess.Move, float] = {}
        for move in moves:
            score = 0.0
            piece = board.piece_at(move.from_square)
            if piece is None:
                logits[move] = 0.0
                continue

            from_rank = chess.square_rank(move.from_square)
            to_rank = chess.square_rank(move.to_square)
            to_file = chess.square_file(move.to_square)
            rank_delta = (to_rank - from_rank) * forward

            # Recapture instinct
            if last_move is not None and move.to_square == last_move.to_square and board.is_capture(move):
                score += 1.55

            # Captures and checks naturally draw human attention
            if board.is_capture(move):
                score += 0.65
            if board.gives_check(move):
                score += 0.55

            # Castling feels very natural and safe
            if board.is_castling(move):
                score += 1.25

            # Center control
            if move.to_square in _CENTER:
                score += 0.55
            elif move.to_square in _EXTENDED_CENTER:
                score += 0.25

            # Opening development
            if is_opening and piece.piece_type in (chess.KNIGHT, chess.BISHOP):
                back_rank = 0 if board.turn == chess.WHITE else 7
                if from_rank == back_rank and rank_delta > 0:
                    score += 0.75

            # Slight bias against backward retreats (common human blind spot)
            if rank_delta < 0 and not board.is_capture(move) and piece.piece_type != chess.PAWN:
                score -= 0.40

            # Edge pawn pushes rarely look natural in early/midgame
            if piece.piece_type == chess.PAWN and to_file in (0, 7) and not board.is_capture(move):
                score -= 0.35

            # Locality / tunnel vision near last move
            if last_move is not None:
                dist = chess.square_distance(move.to_square, last_move.to_square)
                if dist <= 2:
                    score += 0.20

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
