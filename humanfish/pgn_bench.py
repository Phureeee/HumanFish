"""Reproducible, leakage-free Elo-banded evaluation against real human PGN games.

Uses:
- A strictly disjoint held-out game range (`start_game >= 5000`)
- A single shared pure-Stockfish ground-truth reference pass so every model is
  measured against identical `best_cp`, `best_wdl`, and `human_acpl`
- Move-stack reconstruction so C++ `pos.last_move_to()` receives the real last move
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import random
import statistics

import chess
import chess.engine
import chess.pgn

from .scoring import cp_to_wdl_expected


@dataclass(frozen=True)
class SamplePosition:
    game_moves_uci: list[str]
    ply: int
    fen: str
    human_move_uci: str
    elo: int
    band: str
    category: str  # recapture | capture | check | quiet


@dataclass(frozen=True)
class RefData:
    ranked_moves: list[str]
    cp_map: dict[str, float]
    wdl_map: dict[str, float]
    best_cp: float
    best_wdl: float
    human_cp_loss: float
    human_wdl_loss: float


@dataclass
class EvalMetrics:
    label: str
    band: str
    positions: int = 0
    top1_hits: int = 0
    top3_hits: int = 0
    in_pool_hits: int = 0
    mrr_sum: float = 0.0
    engine_wdl_losses: list[float] = field(default_factory=list)
    human_wdl_losses: list[float] = field(default_factory=list)
    engine_cp_losses: list[float] = field(default_factory=list)
    human_cp_losses: list[float] = field(default_factory=list)
    cat_hits: dict[str, int] = field(default_factory=dict)
    cat_total: dict[str, int] = field(default_factory=dict)

    def summary(self) -> dict[str, object]:
        n = max(1, self.positions)
        eng_wdl = statistics.mean(self.engine_wdl_losses) if self.engine_wdl_losses else 0.0
        hum_wdl = statistics.mean(self.human_wdl_losses) if self.human_wdl_losses else 0.0
        eng_cp = statistics.mean(self.engine_cp_losses) if self.engine_cp_losses else 0.0
        hum_cp = statistics.mean(self.human_cp_losses) if self.human_cp_losses else 0.0
        cat_acc = {
            cat: round(self.cat_hits.get(cat, 0) / max(1, total), 3)
            for cat, total in sorted(self.cat_total.items())
        }
        return {
            "label": self.label,
            "band": self.band,
            "n": self.positions,
            "top1_match": round(self.top1_hits / n, 4),
            "top3_match": round(self.top3_hits / n, 4),
            "in_pool": round(self.in_pool_hits / n, 4),
            "mrr": round(self.mrr_sum / n, 4),
            "eng_acpl": round(eng_cp, 1),
            "hum_acpl": round(hum_cp, 1),
            "acpl_gap": round(abs(eng_cp - hum_cp), 1),
            "eng_wdl_loss": round(eng_wdl, 4),
            "hum_wdl_loss": round(hum_wdl, 4),
            "wdl_loss_gap": round(abs(eng_wdl - hum_wdl), 4),
            "cat_top1": cat_acc,
        }


def classify_move(board: chess.Board, move: chess.Move, last_move: chess.Move | None) -> str:
    if last_move is not None and move.to_square == last_move.to_square and board.is_capture(move):
        return "recapture"
    if board.is_capture(move):
        return "capture"
    if board.gives_check(move):
        return "check"
    return "quiet"


def _elo_band(elo: int) -> str | None:
    if 1400 <= elo <= 1600:
        return "1400-1600"
    if 1700 <= elo <= 1900:
        return "1700-1900"
    if elo >= 2000:
        return "2000+"
    return None


def sample_positions(
    pgn_path: Path,
    per_band: int = 100,
    seed: int = 99991,
    start_game: int = 5000,
    min_ply: int = 8,
    max_ply: int = 70,
) -> list[SamplePosition]:
    """Deterministically sample disjoint held-out human positions across Elo bands."""
    rng = random.Random(seed)
    pools: dict[str, list[SamplePosition]] = {
        "1400-1600": [],
        "1700-1900": [],
        "2000+": [],
    }
    target_pool = per_band * 6

    with pgn_path.open("r", encoding="utf-8", errors="replace") as fh:
        game_idx = -1
        while True:
            if all(len(v) >= target_pool for v in pools.values()):
                break
            game = chess.pgn.read_game(fh)
            if game is None:
                break
            game_idx += 1
            if game_idx < start_game:
                continue
            headers = game.headers
            tc = headers.get("TimeControl", "")
            if tc and tc != "-" and "+" in tc:
                try:
                    if int(tc.split("+")[0]) < 120:
                        continue
                except ValueError:
                    pass
            try:
                w_elo = int(headers.get("WhiteElo", "0"))
                b_elo = int(headers.get("BlackElo", "0"))
            except ValueError:
                continue

            moves = list(game.mainline_moves())
            if len(moves) < min_ply + 6:
                continue
            moves_uci = [m.uci() for m in moves]
            candidate_plies = list(range(min_ply, min(max_ply, len(moves))))
            chosen_plies = set(rng.sample(candidate_plies, k=min(3, len(candidate_plies))))
            board = game.board()
            last_move: chess.Move | None = None
            for ply, mv in enumerate(moves):
                if ply in chosen_plies and board.legal_moves.count() >= 4:
                    elo = w_elo if board.turn == chess.WHITE else b_elo
                    band = _elo_band(elo)
                    if band is not None and len(pools[band]) < target_pool:
                        cat = classify_move(board, mv, last_move)
                        pools[band].append(
                            SamplePosition(
                                game_moves_uci=moves_uci[:ply],
                                ply=ply,
                                fen=board.fen(),
                                human_move_uci=mv.uci(),
                                elo=elo,
                                band=band,
                                category=cat,
                            )
                        )
                last_move = mv
                board.push(mv)

    selected: list[SamplePosition] = []
    for band in ("1400-1600", "1700-1900", "2000+"):
        pool = pools[band]
        rng.shuffle(pool)
        selected.extend(pool[:per_band])
    return selected


def reconstruct_board(pos: SamplePosition) -> chess.Board:
    board = chess.Board()
    for uci in pos.game_moves_uci:
        board.push_uci(uci)
    return board


def build_references(
    binary: str,
    positions: list[SamplePosition],
    ref_depth: int = 10,
    multipv: int = 10,
) -> list[RefData]:
    refs: list[RefData] = []
    with chess.engine.SimpleEngine.popen_uci(binary) as eng:
        eng.configure({"HumanMode": False, "Threads": 1, "Hash": 64})
        for pos in positions:
            board = reconstruct_board(pos)
            pv_k = min(multipv, board.legal_moves.count())
            infos = eng.analyse(board, chess.engine.Limit(depth=ref_depth), multipv=pv_k)
            info_list = infos if isinstance(infos, list) else [infos]

            ranked: list[str] = []
            cp_map: dict[str, float] = {}
            wdl_map: dict[str, float] = {}
            for info in info_list:
                pv = info.get("pv")
                sc = info.get("score")
                if pv and sc:
                    mv_u = pv[0].uci()
                    pov = sc.pov(board.turn)
                    cp = float(pov.score(mate_score=10000) or 0)
                    ranked.append(mv_u)
                    cp_map[mv_u] = cp
                    wdl_map[mv_u] = cp_to_wdl_expected(cp, pov.mate())

            best_cp = max(cp_map.values()) if cp_map else 0.0
            best_wdl = max(wdl_map.values()) if wdl_map else 0.5
            h_mv = pos.human_move_uci
            if h_mv in cp_map:
                h_cp = cp_map[h_mv]
                h_wdl = wdl_map[h_mv]
            else:
                after = board.copy(stack=False)
                after.push_uci(h_mv)
                h_info = eng.analyse(after, chess.engine.Limit(depth=max(4, ref_depth - 2)))
                h_sc = h_info.get("score")
                if h_sc is not None:
                    h_pov = h_sc.pov(board.turn)
                    h_cp = float(h_pov.score(mate_score=10000) or 0)
                    h_wdl = cp_to_wdl_expected(h_cp, h_pov.mate())
                else:
                    h_cp, h_wdl = best_cp, best_wdl

            refs.append(
                RefData(
                    ranked_moves=ranked,
                    cp_map=cp_map,
                    wdl_map=wdl_map,
                    best_cp=best_cp,
                    best_wdl=best_wdl,
                    human_cp_loss=min(600.0, max(0.0, best_cp - h_cp)),
                    human_wdl_loss=max(0.0, best_wdl - h_wdl),
                )
            )
    return refs


def evaluate_model(
    binary: str,
    positions: list[SamplePosition],
    refs: list[RefData],
    label: str,
    options: dict[str, object],
    depth: int = 8,
    use_band_elo: bool = False,
) -> list[dict[str, object]]:
    by_band: dict[str, EvalMetrics] = {}
    band_elo_map = {"1400-1600": 1500, "1700-1900": 1800, "2000+": 2150}

    with chess.engine.SimpleEngine.popen_uci(binary) as eng:
        base_opts = {"Threads": 1, "Hash": 64, **options}
        eng.configure(base_opts)
        current_elo: int | None = None

        for pos, ref in zip(positions, refs):
            if use_band_elo:
                target = band_elo_map[pos.band]
                if target != current_elo:
                    eng.configure({"HumanElo": target})
                    current_elo = target

            metrics = by_band.setdefault(pos.band, EvalMetrics(label=label, band=pos.band))
            board = reconstruct_board(pos)
            play_res = eng.play(board, chess.engine.Limit(depth=depth))
            chosen_mv = play_res.move
            if chosen_mv is None:
                continue
            chosen_u = chosen_mv.uci()

            ordered = [chosen_u] + [m for m in ref.ranked_moves if m != chosen_u]
            metrics.positions += 1
            metrics.cat_total[pos.category] = metrics.cat_total.get(pos.category, 0) + 1
            if chosen_u == pos.human_move_uci:
                metrics.top1_hits += 1
                metrics.cat_hits[pos.category] = metrics.cat_hits.get(pos.category, 0) + 1
            if pos.human_move_uci in ordered[:3]:
                metrics.top3_hits += 1
            if pos.human_move_uci in ordered:
                metrics.in_pool_hits += 1
                metrics.mrr_sum += 1.0 / (ordered.index(pos.human_move_uci) + 1)

            eng_cp = ref.cp_map.get(chosen_u)
            eng_wdl = ref.wdl_map.get(chosen_u)
            if eng_cp is None or eng_wdl is None:
                eng_cp, eng_wdl = ref.best_cp, ref.best_wdl
            metrics.engine_cp_losses.append(min(600.0, max(0.0, ref.best_cp - eng_cp)))
            metrics.engine_wdl_losses.append(max(0.0, ref.best_wdl - eng_wdl))
            metrics.human_cp_losses.append(ref.human_cp_loss)
            metrics.human_wdl_losses.append(ref.human_wdl_loss)

    return [by_band[b].summary() for b in ("1400-1600", "1700-1900", "2000+") if b in by_band]


def print_table(rows: list[dict[str, object]]) -> None:
    hdr = (
        f"{'Label':<28} {'Band':<10} {'N':>4} {'Top1':>6} {'Top3':>6} "
        f"{'MRR':>6} {'eACPL':>6} {'hACPL':>6} {'Gap':>6} {'WDLgap':>7}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(
            f"{str(r['label']):<28} {str(r['band']):<10} {int(r['n']):4d} "
            f"{float(r['top1_match'])*100:5.1f}% {float(r['top3_match'])*100:5.1f}% "
            f"{float(r['mrr']):6.3f} {float(r['eng_acpl']):6.1f} {float(r['hum_acpl']):6.1f} "
            f"{float(r['acpl_gap']):6.1f} {float(r['wdl_loss_gap']):7.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Leakage-free Elo-banded human PGN benchmark.")
    parser.add_argument("--pgn", type=Path, required=True)
    parser.add_argument("--v1-binary", type=str, default="bin/humanfish")
    parser.add_argument("--v2-binary", type=str, default="bin/humanfish-v2")
    parser.add_argument("--per-band", type=int, default=100)
    parser.add_argument("--seed", type=int, default=99991)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--ref-depth", type=int, default=10)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    positions = sample_positions(args.pgn, per_band=args.per_band, seed=args.seed, start_game=5000)
    print(f"Sampled {len(positions)} disjoint held-out human positions (seed={args.seed}, start_game=5000)")
    refs = build_references(str(Path(args.v2_binary).resolve()), positions, ref_depth=args.ref_depth)

    all_rows: list[dict[str, object]] = []
    configs = [
        ("Stockfish (Pure)", args.v2_binary, {"HumanMode": False}, False),
        (
            "HumanFish v1 (Heuristic)",
            args.v1_binary,
            {"HumanMode": True, "HumanFear": 85, "HumanNatural": 100, "HumanTemp": 0, "HumanMultiPV": 10},
            False,
        ),
        (
            "HumanFish v2 (Learned+Elo)",
            args.v2_binary,
            {"HumanMode": True, "HumanFear": 65, "HumanNatural": 70, "HumanTemp": 0, "HumanMultiPV": 10, "HumanSeed": 42},
            True,
        ),
    ]
    for label, binary, opts, use_elo in configs:
        rows = evaluate_model(
            str(Path(binary).resolve()), positions, refs, label, opts, depth=args.depth, use_band_elo=use_elo
        )
        all_rows.extend(rows)

    print_table(all_rows)
    if args.json_out:
        args.json_out.write_text(json.dumps(all_rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
