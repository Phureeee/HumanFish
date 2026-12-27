"""Replay both selectors on the same native candidates and verify every bestmove."""
import json
import math
from pathlib import Path


def rankings(row, weights):
    moves, x = zip(*[(m, list(map(float, features))) for m, *features in row["trace"]])
    elo = (row["target"] - 1200) / 1000
    normalizer = sum(math.exp(v[11]) for v in x)
    old = [-(2.6 + 6 * elo) * v[1]
           + 0.55 * (1 - 0.45 * elo) * math.log(max(1e-6, math.exp(v[11]) / normalizer))
           - 0.45 * (1 - 0.55 * elo) * v[-1] for v in x]
    new = [sum(w * f for w, f in zip(weights, v, strict=True)) for v in x]

    def ordered(scores):
        return sorted(moves, key=dict(zip(moves, scores)).get, reverse=True)

    return {"search_order": moves, "v2": ordered(old), "v3": ordered(new)}


def main():
    patch = Path("patches/humanfish-v3.patch").read_text()
    raw = patch.split("54> Weights = {")[1].split("};")[0].replace("\n+", "")
    weights = list(map(float, raw.split(",")))
    ranks = {key: [] for key in ("search_order", "v2", "v3")}
    for split in ("test1", "test2"):
        def load(name):
            return json.loads(Path(f"data/{split}-{name}.json").read_text())

        for row, old, new in zip(load("features"), load("v2"), load("v3"), strict=True):
            orders = rankings(row, weights)
            for name, run in [("v2", old), ("v3", new)]:
                if row["site"] != run["site"] or orders[name][0] != run["prediction"]:
                    raise ValueError((row["site"], name, "replay disagreement"))
            for name, moves in orders.items():
                ranks[name].append(moves.index(row["human"]) + 1 if row["human"] in moves else 0)
    for key, values in ranks.items():
        print(key, len(values), "in pool", sum(map(bool, values)), "top1", values.count(1),
              "top3", sum(0 < v <= 3 for v in values),
              "MRR", round(sum(1/v for v in values if v) / len(values), 5))


if __name__ == "__main__":
    main()
