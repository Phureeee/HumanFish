"""Recompute March ranking metrics and paired intervals from public move lists."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

from compare_predictions import paired

CSV = Path("benchmarks/march.csv")


def export():
    from v4_eval import coefficients, read

    weights = {name: coefficients(name) for name in ("v3", "v4")}
    rows = []
    for split in ("march1", "march2"):
        runs = [read(f"{split}-{name}") for name in ("pure", "v3", "v4")]
        for sf, older, newer in zip(*runs, strict=True):
            if any(sf[k] != older[k] or sf[k] != newer[k] for k in ("site", "history", "human", "target")):
                raise ValueError("Mismatched benchmark inputs")
            row = dict(split=split, game=sf["site"].split("/")[-1], ply=len(sf["history"].split()),
                       target=sf["target"], human=sf["human"], stockfish=sf["prediction"])
            for name, run in (("v3", older), ("v4", newer)):
                scores = {}
                for move, *features in run["trace"]:
                    scores[move] = sum(float(x)*w for x, w in zip(features, weights[name], strict=True))
                order = sorted(scores, key=scores.get, reverse=True)
                if order[0] != run["prediction"]:
                    raise ValueError(f"Ranking disagrees for {row['game']}")
                row[name] = " ".join(order)
            rows.append(row)
    with CSV.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def verify(rows, expected):
    if len(rows) != expected["n"]:
        raise ValueError("Unexpected sample size")
    hits = {}
    for name in ("v3", "v4"):
        ranks = []
        for row in rows:
            moves = row[name].split()
            if not moves or len(moves) != len(set(moves)):
                raise ValueError(f"Invalid candidates for {row['game']}")
            ranks.append(moves.index(row["human"]) + 1 if row["human"] in moves else 0)
        hits[name] = [r == 1 for r in ranks]
        hits[name + "_3"] = [0 < r <= 3 for r in ranks]
        values = dict(top1=mean(hits[name]), top3=mean(hits[name + "_3"]),
                      coverage=mean(bool(r) for r in ranks), mrr=mean(1/r if r else 0 for r in ranks))
        for metric, value in values.items():
            if not math.isclose(value, expected[name][metric], abs_tol=0.00000051):
                raise ValueError(f"{name} {metric} disagrees with the published estimate")
    stockfish = [r["stockfish"] == r["human"] for r in rows]
    if mean(stockfish) != expected["stockfish_top1"]:
        raise ValueError("Stockfish accuracy mismatch")
    for metric, before, after in (("top1", hits["v3"], hits["v4"]),
                                  ("top3", hits["v3_3"], hits["v4_3"]),
                                  ("vs_stockfish", stockfish, hits["v4"])):
        if paired(before, after) != expected[metric]:
            raise ValueError(f"Paired comparison failed for {metric}")
    print(f'{len(rows):4d} games   Stockfish {mean(stockfish):.2%}   '
          f'v3 {mean(hits["v3"]):.2%}   v4 {mean(hits["v4"]):.2%}   '
          f'v4 Top-3 {mean(hits["v4_3"]):.2%}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true", help="Rebuild CSV from local engine traces")
    if parser.parse_args().export:
        export()
    with CSV.open(newline="") as source:
        rows = list(csv.DictReader(source))
    if len({r["game"] for r in rows}) != len(rows):
        raise ValueError("Duplicate game")
    report = json.loads(Path("benchmarks/v4.json").read_text())
    verify(rows, report["all"])
    for key in ("target", "split"):
        for value in sorted({r[key] for r in rows}):
            print(value, end="  ")
            verify([r for r in rows if r[key] == value], report[value])


if __name__ == "__main__":
    main()
