"""Train fast, C++-native logistic human move-prior weights from real Lichess PGNs.

Uses strictly games [0, train_games) so held-out evaluation on games >= 5000 has
zero data leakage. Fits one weight vector per Elo band using softmax
cross-entropy (L2-regularized gradient descent) over all legal moves.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random

import chess
import chess.pgn

FEATURES = [
    "is_recapture",
    "is_capture",
    "cap_gain_norm",
    "is_check",
    "is_castling",
    "is_promo",
    "escape_attacked",
    "center_sq",
    "ext_center_sq",
    "opening_dev",
    "backward_retreat",
    "edge_pawn",
    "near_last_move",
    "lands_on_opp_pawn_atk",
    "forward_push",
    "toward_opp_king",
    "moved_same_piece",
]

PIECE_VAL = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.0,
    chess.BISHOP: 3.1,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 0.0,
}
CENTER = {chess.E4, chess.D4, chess.E5, chess.D5}
EXT_CENTER = {
    chess.C3, chess.D3, chess.E3, chess.F3,
    chess.C4, chess.F4, chess.C5, chess.F5,
    chess.C6, chess.D6, chess.E6, chess.F6,
}


def extract_features(
    board: chess.Board,
    move: chess.Move,
    last_move: chess.Move | None,
    opp_pawn_attacks: int,
) -> list[float]:
    us = board.turn
    opp = not us
    from_sq = move.from_square
    to_sq = move.to_square
    piece = board.piece_at(from_sq)
    if piece is None:
        return [0.0] * len(FEATURES)

    pt = piece.piece_type
    fwd = 1 if us == chess.WHITE else -1
    fr_r, to_r = chess.square_rank(from_sq), chess.square_rank(to_sq)
    to_f = chess.square_file(to_sq)
    rank_diff = (to_r - fr_r) * fwd

    is_cap = board.is_capture(move)
    is_recap = 1.0 if (last_move is not None and to_sq == last_move.to_square and is_cap) else 0.0
    cap_gain = 0.0
    if is_cap:
        cap_piece = board.piece_at(to_sq)
        if cap_piece is not None:
            cap_gain = max(-1.0, min(1.0, (PIECE_VAL[cap_piece.piece_type] - 0.5 * PIECE_VAL[pt]) / 9.0))
        else:
            cap_gain = 0.1  # en passant

    is_chk = 1.0 if board.gives_check(move) else 0.0
    is_cas = 1.0 if board.is_castling(move) else 0.0
    is_pro = 1.0 if move.promotion is not None else 0.0

    # Escape an attacked piece to a safer square
    escape = 0.0
    if pt != chess.KING and board.is_attacked_by(opp, from_sq):
        own_def = len(board.attackers(us, from_sq))
        opp_att = len(board.attackers(opp, from_sq))
        if opp_att > own_def or opp_att > 0:
            if not board.is_attacked_by(opp, to_sq):
                escape = min(1.0, PIECE_VAL[pt] / 5.0)
            elif len(board.attackers(us, to_sq)) >= len(board.attackers(opp, to_sq)):
                escape = 0.35 * min(1.0, PIECE_VAL[pt] / 5.0)

    c_sq = 1.0 if to_sq in CENTER else 0.0
    ec_sq = 1.0 if (to_sq in EXT_CENTER and to_sq not in CENTER) else 0.0

    back_rank = 0 if us == chess.WHITE else 7
    open_dev = 1.0 if (board.fullmove_number <= 12 and pt in (chess.KNIGHT, chess.BISHOP) and fr_r == back_rank and rank_diff > 0) else 0.0
    back_ret = 1.0 if (rank_diff < 0 and not is_cap and pt != chess.PAWN) else 0.0
    edge_p = 1.0 if (pt == chess.PAWN and to_f in (0, 7) and not is_cap) else 0.0
    near_last = 1.0 if (last_move is not None and chess.square_distance(to_sq, last_move.to_square) <= 2) else 0.0
    opp_pawn_atk = 1.0 if ((opp_pawn_attacks >> to_sq) & 1) else 0.0
    fwd_push = 1.0 if rank_diff > 0 else 0.0

    opp_king = board.king(opp)
    toward_k = 0.0
    if opp_king is not None and pt != chess.KING:
        d_before = chess.square_distance(from_sq, opp_king)
        d_after = chess.square_distance(to_sq, opp_king)
        if d_after < d_before:
            toward_k = 1.0

    # Same-piece follow-up is slightly rarer except captures/checks
    moved_same = 0.0
    if len(board.move_stack) >= 2:
        prev_own = board.move_stack[-2]
        if prev_own.to_square == from_sq and not is_cap:
            moved_same = 1.0

    return [
        is_recap,
        1.0 if is_cap else 0.0,
        cap_gain,
        is_chk,
        is_cas,
        is_pro,
        escape,
        c_sq,
        ec_sq,
        open_dev,
        back_ret,
        edge_p,
        near_last,
        opp_pawn_atk,
        fwd_push,
        toward_k,
        moved_same,
    ]


def opp_pawn_attack_bb(board: chess.Board) -> int:
    opp = not board.turn
    pawns = int(board.pieces(chess.PAWN, opp))
    if opp == chess.WHITE:
        left = (pawns & ~int(chess.BB_FILE_A)) << 7
        right = (pawns & ~int(chess.BB_FILE_H)) << 9
    else:
        left = (pawns & ~int(chess.BB_FILE_A)) >> 9
        right = (pawns & ~int(chess.BB_FILE_H)) >> 7
    return (left | right) & ((1 << 64) - 1)


def band_of(elo: int) -> str | None:
    if 1400 <= elo <= 1600:
        return "1400-1600"
    if 1700 <= elo <= 1900:
        return "1700-1900"
    if elo >= 2000:
        return "2000+"
    return None


def main() -> None:
    pgn_path = Path("/home/phuree/Documents/Projects/RAD_HumanFish/data/lichess_sample.pgn")
    rng = random.Random(1337)
    samples: dict[str, list[tuple[list[list[float]], int]]] = {
        "1400-1600": [],
        "1700-1900": [],
        "2000+": [],
    }
    max_per_band = 1400

    with pgn_path.open("r", encoding="utf-8", errors="replace") as fh:
        for game_idx in range(4500):
            if all(len(v) >= max_per_band for v in samples.values()):
                break
            game = chess.pgn.read_game(fh)
            if game is None:
                break
            tc = game.headers.get("TimeControl", "")
            if tc and "+" in tc:
                try:
                    if int(tc.split("+")[0]) < 120:
                        continue
                except ValueError:
                    pass
            try:
                w_elo = int(game.headers.get("WhiteElo", "0"))
                b_elo = int(game.headers.get("BlackElo", "0"))
            except ValueError:
                continue

            moves = list(game.mainline_moves())
            if len(moves) < 16:
                continue
            cand_plies = list(range(6, min(70, len(moves))))
            pick_plies = set(rng.sample(cand_plies, k=min(4, len(cand_plies))))
            board = game.board()
            last_mv: chess.Move | None = None
            for ply, mv in enumerate(moves):
                if ply in pick_plies:
                    elo = w_elo if board.turn == chess.WHITE else b_elo
                    b = band_of(elo)
                    if b is not None and len(samples[b]) < max_per_band:
                        legal = list(board.legal_moves)
                        if len(legal) >= 4 and mv in legal:
                            p_atk = opp_pawn_attack_bb(board)
                            feats = [extract_features(board, m, last_mv, p_atk) for m in legal]
                            target = legal.index(mv)
                            samples[b].append((feats, target))
                last_mv = mv
                board.push(mv)

    # Fit softmax cross-entropy weights per band with SGD + L2
    d = len(FEATURES)
    all_samples = samples["1400-1600"] + samples["1700-1900"] + samples["2000+"]
    for name, data in [("global", all_samples), *samples.items()]:
        w = [0.0] * d
        lr = 0.08
        l2 = 1e-3
        for epoch in range(10):
            rng.shuffle(data)
            correct = 0
            nll = 0.0
            for feats, target in data:
                logits = [sum(wi * fi for wi, fi in zip(w, f)) for f in feats]
                m = max(logits)
                exps = [math.exp(x - m) for x in logits]
                s = sum(exps)
                probs = [e / s for e in exps]
                if max(range(len(probs)), key=lambda i: probs[i]) == target:
                    correct += 1
                nll -= math.log(max(1e-12, probs[target]))
                # Gradient
                grad = [0.0] * d
                for i, f in enumerate(feats):
                    coeff = probs[i] - (1.0 if i == target else 0.0)
                    for j in range(d):
                        grad[j] += coeff * f[j]
                for j in range(d):
                    w[j] -= lr * (grad[j] + l2 * w[j])
            lr *= 0.85
        print(f"=== {name} (n={len(data)}) top1={correct/max(1,len(data)):.3f} nll={nll/max(1,len(data)):.3f} ===")
        print("  " + ", ".join(f"{fn}:{wv:+.3f}" for fn, wv in zip(FEATURES, w)))
        if name == "global":
            out = {"features": FEATURES, "global": w}
        else:
            out[name] = w

    Path("/home/phuree/Documents/Projects/RAD_HumanFish/data/learned_weights.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
