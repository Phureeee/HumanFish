"""Collect fixed-depth feature matrices in independent single-threaded engines."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from prediction import run_chunk


def extract(rows, binary, depth):
    results = run_chunk(rows, binary, "features", depth)
    x = np.zeros((len(rows), 16, 97), dtype=np.float32)
    for i, row in enumerate(results):
        for j, (move, *values) in enumerate(row["trace"]):
            x[i, j, :95] = values
            x[i, j, 95:] = (1, move == row["human"])
    return x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split")
    parser.add_argument("--jobs", type=int, default=10)
    parser.add_argument("--binary", default="bin/humanfish")
    args = parser.parse_args()
    rows = json.loads(Path(f"data/{args.split}.json").read_text())
    out = np.lib.format.open_memmap(f"data/{args.split}-v4.npy", mode="w+", dtype="float32",
                                    shape=(len(rows), 16, 97))
    depth = 4 if args.split == "wide" else 8
    chunk = min(1000, (len(rows) + args.jobs - 1) // args.jobs)
    with ProcessPoolExecutor(args.jobs) as pool:
        tasks = [(i, pool.submit(extract, rows[i:i+chunk], args.binary, depth))
                 for i in range(0, len(rows), chunk)]
        for i, task in tasks:
            values = task.result()
            out[i:i+len(values)] = values
            print(i + len(values), flush=True)
