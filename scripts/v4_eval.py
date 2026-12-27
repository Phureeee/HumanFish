"""Native March benchmark and paired human agreement on repeated February positions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
from statistics import mean

if __package__:
    from .compare_predictions import paired
    from .prediction import run_chunk, TARGETS
else:
    from compare_predictions import paired
    from prediction import run_chunk, TARGETS


def read(name):
    return json.loads(Path(f"data/{name}.json").read_text())


def run(split, version, jobs):
    rows = read(split)
    binary = "bin/humanfish-v3" if version in ("pure", "v3") else "bin/humanfish"
    mode = version if version in ("pure", "fixed") else "features"
    with ThreadPoolExecutor(jobs) as pool:
        jobs_list = [pool.submit(run_chunk, rows[i::jobs], binary, mode, 8)
                     for i in range(jobs)]
        for i, job in enumerate(jobs_list):
            rows[i::jobs] = job.result()
    Path(f"data/{split}-{version}.json").write_text(json.dumps(rows))


def coefficients(version):
    patch = "humanfish-v3" if version == "v3" else "humanfish"
    s = Path(f"patches/{patch}.patch").read_text()
    raw = s.split("> Weights = {")[1].split("};")[0].replace("\n+", "")
    return list(map(float, raw.split(",")))


def score(row, weights):
    moves, scores = [], []
    for m, *vals in row["trace"]:
        moves.append(m)
        scores.append(sum(w * float(v) for w, v in zip(weights, vals, strict=True)))
    order = sorted(range(len(moves)), key=scores.__getitem__, reverse=True)
    if moves[order[0]] != row["prediction"]:
        raise ValueError(f"Trace replay disagrees at {row['site']}")
    human = row["human"]
    rank = order.index(moves.index(human)) + 1 if human in moves else 0
    weights_exp = [math.exp(s - max(scores)) for s in scores]
    confidence = 1 / sum(weights_exp)
    return dict(top1=rank == 1, top3=0 < rank <= 3, mrr=1/rank if rank else 0,
                coverage=bool(rank), brier=(confidence - (rank == 1))**2 if rank else None)


def summarize(rows):
    out = {}
    for version in ("v3", "v4"):
        out[version] = {k: round(mean(r[version][k] for r in rows
                                     if r[version][k] is not None), 6)
                        for k in rows[0][version]}
    out["n"] = len(rows)
    for key in ("fixed", "v3_on_16"):
        out[key] = paired([r[key] for r in rows], [r["v4"]["top1"] for r in rows])
        out[key]["baseline_top1"] = mean(r[key] for r in rows)
    out["stockfish_top1"] = mean(r["pure"] for r in rows)
    out["vs_stockfish"] = paired([r["pure"] for r in rows], [r["v4"]["top1"] for r in rows])
    for k in ["top1", "top3"]:
        out[k] = paired([r["v3"][k] for r in rows], [r["v4"][k] for r in rows])
    return out


def compare():
    versions = ("v3", "v4")
    weights = {v: coefficients(v) for v in versions}
    results = []
    seen = set()
    for split in ("march1", "march2"):
        runs = [read(f"{split}-{v}") for v in versions]
        for a, b, sf, fixed in zip(*runs, read(f"{split}-pure"), read(f"{split}-fixed"), strict=True):
            if any(a[k] != b[k] or a[k] != sf[k] or a[k] != fixed[k] for k in ("site", "target", "human", "history")) or a["site"] in seen:
                raise ValueError("Unpaired or repeated game")
            seen.add(a["site"])
            # v4 preserves the first 53 v3 inputs and moves fear to the end.
            def old_score(candidate):
                values = candidate[1:54] + candidate[-1:]
                return sum(w * float(x) for w, x in zip(weights["v3"], values, strict=True))
            old_move = max(b["trace"], key=old_score)[0]
            results.append(dict(fixed=fixed["prediction"] == a["human"],
                                v3_on_16=old_move == a["human"], split=split, target=a["target"], category=a["category"],
                                pure=sf["prediction"] == a["human"],
                                v3=score(a, weights["v3"]), v4=score(b, weights["v4"])))
    report = {"all": summarize(results)}
    for key in ("target", "split", "category"):
        for value in sorted({r[key] for r in results}):
            report[value] = summarize([r for r in results if r[key] == value])
    matched = read("matched-v4")
    report["repeated_positions"] = {}
    for target in TARGETS:
        group = [r for r in matched if r["target"] == target]
        report["repeated_positions"][target] = dict(
            n=len(group), human_pair=mean(r["agreement"] for r in group),
            model_human=mean(r["counts"].get(r["prediction"], 0) / sum(r["counts"].values())
                             for r in group))
    Path("benchmarks/v4.json").write_text(json.dumps(report, indent=2))
    print(report["all"], report["repeated_positions"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["pure", "v3", "v4", "fixed", "compare"])
    parser.add_argument("--jobs", type=int, default=10)
    args = parser.parse_args()
    if args.mode == "compare":
        compare()
    else:
        for name in ("march1", "march2"):
            run(name, args.mode, args.jobs)
        if args.mode == "v4":
            run("matched", args.mode, args.jobs)
