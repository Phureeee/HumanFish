"""Offline statistical anti-bot / stylometry benchmark for HumanFish research.

Compares Pure Stockfish (`HumanMode=false`) against HumanFish configurations
(`HumanMode=true`) on standard, published chess bot-detection indicators:
- Top-1 / Top-3 agreement with reference Stockfish
- Mean Centipawn Loss (ACPL) and error variance (heavy-tail vs. flat robot curve)
- Natural-move alignment (using HeuristicNaturalPrior)
- Composite local Bot Suspicion Score (0 = human-like, 100 = engine-like)

This runs strictly offline against a local engine binary — no external sites or
services are contacted.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import statistics

import chess
import chess.engine

from .policy import HeuristicNaturalPrior

DEFAULT_FENS: list[str] = [
    # Openings & early middlegames
    chess.STARTING_FEN,
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",  # Ruy Lopez / Italian
    "rnbqkb1r/pp2pppp/3p1n2/8/3NP3/8/PPP2PPP/RNBQKB1R w KQkq - 1 5",  # Open Sicilian
    "rnbqkbnr/ppp2ppp/4p3/3p4/3PP3/8/PPP2PPP/RNBQKBNR w KQkq - 0 3",  # French
    "rnbqkb1r/pppp1ppp/4pn2/8/2PP4/8/PP2PPPP/RNBQKBNR w KQkq - 2 3",  # Indian
    "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 4 7",  # Giuoco Piano
    "rnbq1rk1/pp2ppbp/3p1np1/8/2PNP3/2N5/PP2BPPP/R1BQK2R w KQ - 3 7",  # Dragon/KID
    "r1bqk2r/2ppbppp/p1n2n2/1p2p3/4P3/1B3N2/PPPP1PPP/RNBQR1K1 w kq - 2 7",  # Ruy Lopez Closed
    # Sicilian Najdorf (sharp)
    "rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 6",
    # Tactical / unbalanced middlegames
    "r2q1rk1/pp1nbppp/2p1pn2/3p2B1/3P4/2NBPN2/PPP2PPP/R2Q1RK1 w - - 4 9",
    "r1bq1rk1/1p2bppp/p1nppn2/8/3NP3/2N1B3/PPPQBPPP/R3K2R w KQ - 0 9",  # English Attack
    "r1b2rk1/pp1nqppp/2pbpn2/3p4/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 w - - 4 9",
    "2rq1rk1/pp1bbppp/2n1pn2/3p4/2PP4/1PN1PN2/PB3PPP/R2Q1RK1 w - - 4 10",
    "r1bq1rk1/pp3ppp/2nbpn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 w - - 2 8",
    # Endgame-ish / simplified positions
    "8/5pk1/4p1p1/3pP3/3P4/4K1P1/5P2/8 w - - 0 40",
    "r4rk1/pp3ppp/2p1b3/8/3P4/2P1PN2/PP3PPP/R4RK1 w - - 0 18",
    "2r3k1/pp3ppp/4p3/3n4/3N4/4P3/PP3PPP/2R3K1 w - - 0 22",
    "r2r2k1/1p3ppp/p3p3/4P3/3n4/1B6/PP3PPP/R2R2K1 w - - 0 20",
]


@dataclass(frozen=True)
class Profile:
    name: str
    options: dict[str, object]


@dataclass
class ProfileResult:
    name: str
    positions: int
    top1_sf_match: float
    top3_sf_match: float
    acpl: float
    cp_loss_std: float
    blunder_rate: float
    natural_top3_rate: float
    bot_suspicion_score: float

    def to_dict(self) -> dict[str, float | int | str]:
        return {
            "profile": self.name,
            "positions": self.positions,
            "top1_sf_match": round(self.top1_sf_match, 3),
            "top3_sf_match": round(self.top3_sf_match, 3),
            "acpl": round(self.acpl, 1),
            "cp_loss_std": round(self.cp_loss_std, 1),
            "blunder_rate_ge_100cp": round(self.blunder_rate, 3),
            "natural_top3_rate": round(self.natural_top3_rate, 3),
            "bot_suspicion_score_0_100": round(self.bot_suspicion_score, 1),
        }


def compute_suspicion_score(
    top1_match: float,
    top3_match: float,
    acpl: float,
    cp_loss_std: float,
    natural_top3_rate: float,
) -> float:
    """Heuristic offline bot-suspicion score in [0, 100].

    Higher = more blatantly engine-like (very high SF agreement, near-zero ACPL,
    flat error variance, lower natural-move alignment).
    """
    s_top1 = top1_match * 100.0
    s_top3 = top3_match * 100.0
    s_acpl = max(0.0, 100.0 - acpl * 1.8)
    s_flatness = max(0.0, 100.0 - cp_loss_std * 1.4)
    s_unnatural = (1.0 - natural_top3_rate) * 100.0

    score = 0.35 * s_top1 + 0.15 * s_top3 + 0.25 * s_acpl + 0.15 * s_flatness + 0.10 * s_unnatural
    return max(0.0, min(100.0, score))


def run_benchmark(binary: str, fens: list[str], depth: int = 10, ref_depth: int = 12) -> list[ProfileResult]:
    prior = HeuristicNaturalPrior()

    # 1. Build ground-truth reference evaluations using pure Stockfish (HumanMode=false)
    references: list[tuple[chess.Board, list[chess.Move], dict[chess.Move, float]]] = []
    with chess.engine.SimpleEngine.popen_uci(binary) as ref_eng:
        ref_eng.configure({"HumanMode": False, "Threads": 1, "Hash": 64})
        for fen in fens:
            board = chess.Board(fen)
            multipv = min(8, board.legal_moves.count())
            infos = ref_eng.analyse(board, chess.engine.Limit(depth=ref_depth), multipv=multipv)
            info_list = infos if isinstance(infos, list) else [infos]
            ranked: list[chess.Move] = []
            cp_map: dict[chess.Move, float] = {}
            for info in info_list:
                pv = info.get("pv")
                sc = info.get("score")
                if pv and sc:
                    mv = pv[0]
                    ranked.append(mv)
                    cp_map[mv] = float(sc.pov(board.turn).score(mate_score=10000) or 0)
            references.append((board, ranked, cp_map))

    profiles = [
        Profile("Stockfish (Pure)", {"HumanMode": False}),
        Profile(
            "HumanFish (Default)",
            {"HumanMode": True, "HumanFear": 85, "HumanNatural": 100, "HumanTemp": 45},
        ),
        Profile(
            "HumanFish (Strong Human ~2200)",
            {"HumanMode": True, "HumanFear": 65, "HumanNatural": 80, "HumanTemp": 25},
        ),
        Profile(
            "HumanFish (Club Human ~1500)",
            {"HumanMode": True, "HumanFear": 120, "HumanNatural": 130, "HumanTemp": 85},
        ),
    ]

    results: list[ProfileResult] = []
    for prof in profiles:
        top1_hits = 0
        top3_hits = 0
        nat_hits = 0
        blunders = 0
        cp_losses: list[float] = []

        with chess.engine.SimpleEngine.popen_uci(binary) as eng:
            opts = {"Threads": 1, "Hash": 64, **prof.options}
            eng.configure(opts)
            for board, ranked, cp_map in references:
                res = eng.play(board, chess.engine.Limit(depth=depth))
                mv = res.move
                if mv is None:
                    continue

                if ranked and mv == ranked[0]:
                    top1_hits += 1
                if mv in ranked[:3]:
                    top3_hits += 1

                best_cp = cp_map[ranked[0]] if ranked else 0.0
                if mv in cp_map:
                    loss = max(0.0, best_cp - cp_map[mv])
                else:
                    # Evaluate move outside reference MultiPV
                    board_after = board.copy(stack=False)
                    board_after.push(mv)
                    info = eng.analyse(board_after, chess.engine.Limit(depth=max(6, ref_depth - 2)))
                    opp_sc = info.get("score")
                    mv_cp = -float(opp_sc.pov(board_after.turn).score(mate_score=10000) or 0) if opp_sc else best_cp
                    loss = max(0.0, best_cp - mv_cp)
                cp_losses.append(min(loss, 600.0))
                if loss >= 100.0:
                    blunders += 1

                legal = list(board.legal_moves)
                probs = prior.score_moves(board, legal)
                top3_nat = sorted(probs, key=lambda m: probs[m], reverse=True)[:3]
                if mv in top3_nat:
                    nat_hits += 1

        n = max(1, len(cp_losses))
        top1 = top1_hits / n
        top3 = top3_hits / n
        acpl = statistics.mean(cp_losses) if cp_losses else 0.0
        std = statistics.pstdev(cp_losses) if len(cp_losses) > 1 else 0.0
        blunder_rate = blunders / n
        nat_rate = nat_hits / n
        susp = compute_suspicion_score(top1, top3, acpl, std, nat_rate)

        results.append(
            ProfileResult(
                name=prof.name,
                positions=n,
                top1_sf_match=top1,
                top3_sf_match=top3,
                acpl=acpl,
                cp_loss_std=std,
                blunder_rate=blunder_rate,
                natural_top3_rate=nat_rate,
                bot_suspicion_score=susp,
            )
        )

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run offline anti-bot stylometry benchmark on HumanFish.")
    parser.add_argument("--binary", default="bin/humanfish", help="Path to compiled HumanFish binary.")
    parser.add_argument("--depth", type=int, default=9, help="Search depth for tested profiles.")
    parser.add_argument("--ref-depth", type=int, default=11, help="Reference pure Stockfish depth.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args()

    binary = str(Path(args.binary).resolve())
    results = run_benchmark(binary=binary, fens=DEFAULT_FENS, depth=args.depth, ref_depth=args.ref_depth)

    if args.json:
        print(json.dumps([r.to_dict() for r in results], indent=2))
        return

    header = f"{'Profile':<32} {'Top1':>6} {'Top3':>6} {'ACPL':>6} {'Std':>6} {'Blnd':>6} {'Nat3':>6} {'Bot%':>6}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r.name:<32} "
            f"{r.top1_sf_match*100:5.1f}% "
            f"{r.top3_sf_match*100:5.1f}% "
            f"{r.acpl:6.1f} "
            f"{r.cp_loss_std:6.1f} "
            f"{r.blunder_rate*100:5.1f}% "
            f"{r.natural_top3_rate*100:5.1f}% "
            f"{r.bot_suspicion_score:5.1f}%"
        )


if __name__ == "__main__":
    main()
