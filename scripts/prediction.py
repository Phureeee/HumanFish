"""Build game-disjoint datasets and measure native bestmove predictions."""
import argparse
import io
import json
import random
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import chess.pgn

from humanfish.pgn_bench import classify_move

TARGETS = (1500, 1800, 2150)


def sample(path, start, stop, size, seed, training=False):
    rng = random.Random(seed)
    games = path.read_text().split('[Event "')[1:][start:stop]
    rng.shuffle(games)
    counts = dict.fromkeys(TARGETS, 0)
    for raw in games:
        if not training and min(counts.values()) == size:
            return
        if not raw.startswith("Rated ") or '[FEN ' in raw:
            continue
        tc = re.search(r'\[TimeControl "(\d+)\+', raw)
        ratings = re.findall(r'\[(?:White|Black)Elo "(\d+)"', raw)
        if not tc or int(tc[1]) < 120 or len(ratings) != 2:
            continue
        targets = [min(TARGETS, key=lambda t: abs(int(r)-t)) for r in ratings]
        sides = [i for i, target in enumerate(targets)
                 if counts[target] < size and abs(int(ratings[i])-target) <= 100]
        if not sides and not training:
            continue
        game = chess.pgn.read_game(io.StringIO('[Event "' + raw))
        moves = list(game.mainline_moves())
        if game.errors or len(moves) < 14 or game.headers["Result"] == "*":
            continue
        plies = [p for p in range(8, min(70, len(moves))) if training or p % 2 in sides]
        rng.shuffle(plies)
        for ply in plies:
            board = game.board()
            for move in moves[:ply]:
                board.push(move)
            if board.legal_moves.count() < 4:
                continue
            target = targets[ply % 2]
            counts[target] += 1
            yield dict(site=game.headers["Site"], elo=int(ratings[ply % 2]),
                       target=int(ratings[ply % 2]) if training else target,
                       history=" ".join(m.uci() for m in moves[:ply]), human=moves[ply].uci(),
                       category=classify_move(board, moves[ply], board.peek()))
            break
    if not training and min(counts.values()) < size:
        raise ValueError(counts)


def generate():
    seen = set()
    for name, path, start, stop, size, seed in [
        ("train", "lichess_sample", 0, 14000, 14000, 7123),
        ("dev", "feb", 0, 30000, 200, 31415),
        ("test1", "feb", 30000, 90000, 300, 99991),
        ("test2", "feb", 90000, None, 300, 27183),
    ]:
        rows = list(sample(Path(f"data/{path}.pgn"), start, stop, size, seed, name == "train"))
        for row in rows:
            if row["site"] in seen:
                raise ValueError("Duplicate game")
            seen.add(row["site"])
        print(name, len(rows), flush=True)
        Path(f"data/{name}.json").write_text(json.dumps(rows))


def run_chunk(rows, binary, mode, depth):
    with subprocess.Popen([binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        def send(cmd):
            print(cmd, file=proc.stdin, flush=True)

        def receive(prefix):
            for line in proc.stdout:
                if line.startswith(prefix):
                    return line.strip()
            raise RuntimeError("Unexpected engine exit")

        send("uci")
        options = {}
        for line in proc.stdout:
            if line.startswith("option name "):
                options[line.split(" type ")[0][12:]] = line
            if line.startswith("uciok"):
                break
        if "HumanMode" not in options or (mode == "v2" and "HumanTrace" in options) or (
            mode in ("v3", "features", "fixed") and "HumanTrace" not in options
        ):
            proc.kill()
            raise ValueError(f"Unexpected engine for {mode}: {binary}")
        send("setoption name HumanMode value " + ("false" if mode == "pure" else "true"))
        send("setoption name HumanTemp value 0")
        if mode == "features":
            send("setoption name HumanTrace value true")
        results = []
        for row in rows:
            elo = 1800 if mode == "fixed" else min(2800, max(1000, row["target"]))
            send(f"setoption name HumanElo value {elo}")
            send("ucinewgame")
            send("isready")
            receive("readyok")
            send("position startpos moves " + row["history"])
            send(f"go depth {depth}")
            trace = []
            for line in proc.stdout:
                if line.startswith("info string hfdata "):
                    trace.append(line.split()[3:])
                if line.startswith("bestmove "):
                    move = line.split()[1]
                    break
            else:
                raise RuntimeError("Engine stopped")
            if mode == "features" and not trace:
                raise RuntimeError("Missing features")
            results.append(dict(**row, prediction=move, trace=trace))
        send("quit")
        return results


def run(args):
    rows = json.loads(Path(f"data/{args.split}.json").read_text())
    with ThreadPoolExecutor(args.jobs) as pool:
        futures = [pool.submit(run_chunk, rows[i::args.jobs], args.binary, args.mode, args.depth)
                   for i in range(args.jobs)]
        for i, future in enumerate(futures):
            rows[i::args.jobs] = future.result()
    Path(f"data/{args.split}-{args.mode}.json").write_text(json.dumps(rows))
    for key in ("category",) if args.split == "train" else ("target", "category"):
        for value in sorted({r[key] for r in rows}):
            group = [r for r in rows if r[key] == value]
            print(value, sum(r["prediction"] == r["human"] for r in group), len(group))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["generate", "train", "dev", "test1", "test2"])
    parser.add_argument("mode", nargs="?", choices=("pure", "v2", "v3", "features", "fixed"), default="v3")
    parser.add_argument("--binary")
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--jobs", type=int, default=10)
    args = parser.parse_args()
    if args.split == "generate":
        generate()
    else:
        args.binary = args.binary or ("bin/baseline" if args.mode in ("pure", "v2") else "bin/humanfish-v3")
        run(args)
