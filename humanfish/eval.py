"""Offline PGN evaluation harness for HumanFish human-likeness metrics."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import chess
import chess.pgn

from .config import config_for_elo
from .engine import HumanFishEngine


@dataclass
class EvalSummary:
    positions: int = 0
    top1_match: int = 0
    top3_match: int = 0
    total_wdl_loss: float = 0.0
    total_fear_chosen: float = 0.0
    total_fear_best_sf: float = 0.0

    def to_dict(self) -> dict[str, float | int]:
        n = max(1, self.positions)
        return {
            "positions": self.positions,
            "top1_match_rate": round(self.top1_match / n, 4),
            "top3_match_rate": round(self.top3_match / n, 4),
            "mean_wdl_loss": round(self.total_wdl_loss / n, 4),
            "mean_fear_chosen": round(self.total_fear_chosen / n, 4),
            "mean_fear_best_sf": round(self.total_fear_best_sf / n, 4),
        }


def evaluate_pgn(
    pgn_path: Path,
    stockfish_path: str,
    target_elo: int = 1500,
    max_positions: int = 100,
    fear_weight: float | None = None,
    natural_weight: float | None = None,
    skip_opening_plies: int = 8,
) -> EvalSummary:
    overrides: dict[str, object] = {"stockfish_path": stockfish_path, "simulate_think_time": False}
    if fear_weight is not None:
        overrides["gamma_fear"] = fear_weight
    if natural_weight is not None:
        overrides["beta_natural"] = natural_weight
    config = config_for_elo(target_elo, **overrides)

    summary = EvalSummary()
    with pgn_path.open("r", encoding="utf-8", errors="replace") as fh, HumanFishEngine(config=config) as eng:
        while summary.positions < max_positions:
            game = chess.pgn.read_game(fh)
            if game is None:
                break
            board = game.board()
            for ply, human_move in enumerate(game.mainline_moves()):
                if summary.positions >= max_positions:
                    break
                if ply >= skip_opening_plies and board.legal_moves.count() > 1:
                    chosen, scored, _ = eng.choose_move(board)
                    ranked_moves = [s.move for s in scored]
                    best_sf = max(scored, key=lambda s: s.deep_wdl)

                    summary.positions += 1
                    if ranked_moves and ranked_moves[0] == human_move:
                        summary.top1_match += 1
                    if human_move in ranked_moves[:3]:
                        summary.top3_match += 1
                    summary.total_wdl_loss += max(0.0, best_sf.deep_wdl - chosen.deep_wdl)
                    summary.total_fear_chosen += chosen.fear
                    summary.total_fear_best_sf += best_sf.fear
                board.push(human_move)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate HumanFish human-likeness against a PGN file.")
    parser.add_argument("--pgn", type=Path, required=True, help="Path to local human PGN dataset.")
    parser.add_argument("--stockfish", type=str, default="stockfish", help="Path to Stockfish binary.")
    parser.add_argument("--elo", type=int, default=1500, help="Target Elo preset.")
    parser.add_argument("--max-positions", type=int, default=100, help="Maximum positions to evaluate.")
    parser.add_argument("--fear", type=float, default=None, help="Override fear weight (gamma_fear).")
    parser.add_argument("--natural", type=float, default=None, help="Override naturalness weight (beta_natural).")
    args = parser.parse_args()

    result = evaluate_pgn(
        pgn_path=args.pgn,
        stockfish_path=args.stockfish,
        target_elo=args.elo,
        max_positions=args.max_positions,
        fear_weight=args.fear,
        natural_weight=args.natural,
    )
    print(json.dumps(result.to_dict(), indent=2))


if __name__ == "__main__":
    main()
