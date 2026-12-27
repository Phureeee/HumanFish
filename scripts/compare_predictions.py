"""Paired bestmove comparisons, with one observation per game."""
import json
import math
from pathlib import Path


def paired(before, after):
    wins = sum(b and not a for a, b in zip(before, after, strict=True))
    losses = sum(a and not b for a, b in zip(before, after, strict=True))
    n = len(before)
    delta = (wins - losses) / n
    se = math.sqrt(((wins + losses) / n - delta**2) / (n - 1))
    return dict(gained=wins, lost=losses, delta_pp=round(delta * 100, 3),
                ci95_pp=[round(100 * (delta + z * se), 3) for z in (-1.96, 1.96)])


def compare(splits):
    models = ("pure", "v2", "fixed", "v3")
    runs = {model: [row for split in splits for row in
                    json.loads(Path(f"data/{split}-{model}.json").read_text())]
            for model in models}
    rows = runs["v3"]
    if len({r["site"] for r in rows}) != len(rows):
        raise ValueError("Duplicate games")
    for run in runs.values():
        for a, b in zip(rows, run, strict=True):
            if any(a[k] != b[k] for k in ("site", "history", "human", "target")):
                raise ValueError("Unpaired positions")

    def summary(indices):
        hits = {name: [run[i]["prediction"] == rows[i]["human"] for i in indices]
                for name, run in runs.items()}
        return dict(n=len(indices), hits={k: sum(v) for k, v in hits.items()},
                    **{f"vs_{k}": paired(hits[k], hits["v3"]) for k in models[:-1]})

    result = {"overall": summary(range(len(rows)))}
    for key in ("target", "category"):
        for value in sorted({r[key] for r in rows}):
            result[str(value)] = summary([i for i, r in enumerate(rows) if r[key] == value])
    return result


if __name__ == "__main__":
    print(json.dumps({name: compare(splits) for name, splits in
                      [("99991", ["test1"]), ("27183", ["test2"]),
                       ("combined", ["test1", "test2"])]}, indent=2))
