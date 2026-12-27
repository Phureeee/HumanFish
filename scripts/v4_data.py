"""Build broader January training and independent March evaluation splits."""
import io
import json
import random
import re
import sys
from pathlib import Path

import chess.pgn
from prediction import sample, TARGETS


def january():
    rng = random.Random(4127)
    for raw in Path("data/lichess_sample.pgn").read_text().split('[Event "')[1:14001]:
        tc = re.search(r'\[TimeControl "(\d+)\+', raw)
        if not raw.startswith("Rated ") or not tc or int(tc[1]) < 120:
            continue
        game = chess.pgn.read_game(io.StringIO('[Event "' + raw))
        if not all(game.headers.get(k, "").isdigit() for k in ("WhiteElo", "BlackElo")):
            continue
        moves = list(game.mainline_moves())
        if game.errors or len(moves) < 14 or game.headers["Result"] == "*":
            continue
        board = game.board()
        history = []
        rows = []
        for i, move in enumerate(moves[:70]):
            if i >= 8 and board.legal_moves.count() >= 4:
                elo = int(game.headers["WhiteElo" if board.turn else "BlackElo"])
                rows.append(dict(history=" ".join(history), human=move.uci(), target=elo,
                                 site=game.headers["Site"]))
            board.push(move)
            history.append(move.uci())
        yield from rng.sample(rows, min(13, len(rows)))


def agreement():
    # One observation per player and exact position. Ignore counters and move order.
    groups = {}
    games = Path("data/feb.pgn").read_text().split('[Event "')[1:]
    for index, raw in enumerate(games):
        # The highest rating band is sparse, use the rest of February for it.
        if index >= 30000 and not any(2050 <= int(e) <= 2250 for e in
                                      re.findall(r'Elo "(\d+)"', raw)):
            continue
        tc = re.search(r'\[TimeControl "(\d+)\+', raw)
        if not raw.startswith("Rated ") or not tc or int(tc[1]) < 120:
            continue
        game = chess.pgn.read_game(io.StringIO('[Event "' + raw))
        if not all(game.headers.get(k, "").isdigit() for k in ("WhiteElo", "BlackElo")):
            continue
        if game.errors or game.headers["Result"] == "*":
            continue
        board = game.board()
        history = []
        for i, move in enumerate(game.mainline_moves()):
            if i >= 40:
                break
            if i >= 8:
                side = "White" if board.turn else "Black"
                elo = int(game.headers[side + "Elo"])
                band = min(TARGETS, key=lambda t: abs(t - elo))
                if (index < 30000 or band == 2150) and abs(elo-band) <= 100 and board.legal_moves.count() >= 4:
                    key = (band, board._transposition_key())
                    groups.setdefault(key, {}).setdefault(game.headers[side], (move.uci(), i, " ".join(history)))
            board.push(move)
            history.append(move.uci())
    result = {}
    matched = []
    rng = random.Random(3298)
    for band in TARGETS:
        rates, plies, examples = [], [], []
        for (target, _), players in groups.items():
            if band != target or len(players) < 2:
                continue
            counts = {}
            for m, ply, _ in players.values():
                counts[m] = counts.get(m, 0) + 1
            n = len(players)
            rates.append(sum(c*(c-1) for c in counts.values()) / (n*(n-1)))
            plies.append(min(p for _, p, _ in players.values()))
            (_, _, history), = rng.sample(list(players.values()), 1)
            examples.append(dict(target=band, history=history, counts=counts, agreement=rates[-1]))
        matched.extend(rng.sample(examples, min(350, len(examples))))
        result[band] = dict(positions=len(rates), agreement=sum(rates)/len(rates),
                            before_ply16=sum(p < 16 for p in plies))
    Path("data/matched.json").write_text(json.dumps(matched))
    Path("benchmarks/agreement.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    if sys.argv[1] == "agreement":
        agreement()
    elif sys.argv[1] == "train":
        rows = list(january())
        print(len(rows))
        Path("data/wide.json").write_text(json.dumps(rows))
    else:
        seen = set()
        for name, first, end, seed in [("march1", 0, 70000, 38123), ("march2", 70000, None, 75227)]:
            rows = list(sample(Path("data/mar.pgn"), first, end, 500, seed))
            for r in rows:
                if r["site"] in seen:
                    raise ValueError("Repeated game")
                seen.add(r["site"])
            Path(f"data/{name}.json").write_text(json.dumps(rows))
