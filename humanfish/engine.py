"""Stockfish UCI wrapper powering HumanFish's dual-depth MultiPV analysis."""

from __future__ import annotations

import random
import time
from typing import Sequence

import chess
import chess.engine

from .config import HumanFishConfig
from .policy import HeuristicNaturalPrior, MovePrior
from .scoring import CandidateEval, ScoredMove, estimate_think_time, sample_move, score_candidates


class HumanFishEngine:
    """Wraps a local Stockfish binary to produce human-like moves with fear & priors."""

    def __init__(
        self,
        config: HumanFishConfig | None = None,
        prior: MovePrior | None = None,
    ) -> None:
        self.config = config or HumanFishConfig()
        self.prior = prior or HeuristicNaturalPrior()
        self._rng = random.Random(self.config.seed)
        self._sf: chess.engine.SimpleEngine | None = None

    def open(self) -> None:
        if self._sf is not None:
            return
        self._sf = chess.engine.SimpleEngine.popen_uci(self.config.stockfish_path)
        self._sf.configure(
            {
                "Threads": self.config.threads,
                "Hash": self.config.hash_mb,
            }
        )

    def close(self) -> None:
        if self._sf is not None:
            self._sf.quit()
            self._sf = None

    def __enter__(self) -> "HumanFishEngine":
        self.open()
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _extract_score(self, info: chess.engine.InfoDict, turn: chess.Color) -> tuple[float, int | None, float | None]:
        score_obj = info.get("score")
        if score_obj is None:
            return 0.0, None, 0.5
        pov = score_obj.pov(turn)
        mate = pov.mate()
        cp = float(pov.score(mate_score=10000) or 0)
        wdl = None
        if hasattr(pov, "wdl"):
            try:
                wdl_obj = pov.wdl()
                wdl = float(wdl_obj.expectation())
            except Exception:
                wdl = None
        return cp, mate, wdl

    def analyze_candidates(self, board: chess.Board) -> list[CandidateEval]:
        """Run Stockfish MultiPV at both deep and shallow depths."""
        if self._sf is None:
            raise RuntimeError("Engine is not open. Call open() or use a context manager.")

        legal_count = board.legal_moves.count()
        multipv = max(1, min(self.config.multipv, legal_count))
        if legal_count == 0:
            return []

        deep_infos = self._sf.analyse(
            board,
            chess.engine.Limit(depth=self.config.deep_depth),
            multipv=multipv,
        )
        shallow_infos = self._sf.analyse(
            board,
            chess.engine.Limit(depth=self.config.shallow_depth),
            multipv=multipv,
        )

        deep_list: Sequence[chess.engine.InfoDict] = deep_infos if isinstance(deep_infos, list) else [deep_infos]
        shallow_list: Sequence[chess.engine.InfoDict] = shallow_infos if isinstance(shallow_infos, list) else [shallow_infos]

        shallow_map: dict[chess.Move, tuple[float, int | None, float | None]] = {}
        for info in shallow_list:
            pv = info.get("pv")
            if pv:
                shallow_map[pv[0]] = self._extract_score(info, board.turn)

        candidates: list[CandidateEval] = []
        for info in deep_list:
            pv = info.get("pv")
            if not pv:
                continue
            move = pv[0]
            deep_cp, deep_mate, deep_wdl = self._extract_score(info, board.turn)
            shallow_cp, shallow_mate, shallow_wdl = shallow_map.get(
                move, (deep_cp, deep_mate, deep_wdl)
            )
            candidates.append(
                CandidateEval(
                    move=move,
                    deep_cp=deep_cp,
                    shallow_cp=shallow_cp,
                    deep_mate=deep_mate,
                    shallow_mate=shallow_mate,
                    deep_wdl=deep_wdl,
                    shallow_wdl=shallow_wdl,
                )
            )
        return candidates

    def choose_move(
        self,
        board: chess.Board,
        clock_remaining_s: float | None = None,
    ) -> tuple[ScoredMove, list[ScoredMove], float]:
        """Select a human-like move and return (chosen, all_scored, think_time_s)."""
        candidates = self.analyze_candidates(board)
        if not candidates:
            raise ValueError("No legal moves available in position.")
        scored = score_candidates(board, candidates, self.prior, self.config)
        chosen = sample_move(scored, self.config, clock_remaining_s=clock_remaining_s, rng=self._rng)
        think_s = estimate_think_time(
            board, scored, chosen, clock_remaining_s=clock_remaining_s, rng=self._rng
        )
        if self.config.simulate_think_time:
            time.sleep(think_s)
        return chosen, scored, think_s
