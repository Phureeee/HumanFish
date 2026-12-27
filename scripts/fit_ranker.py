"""Regularized conditional logit on the native search pool, one label per game."""
import json
from pathlib import Path

import numpy as np


def dataset(split):
    rows = json.loads(Path(f"data/{split}-features.json").read_text())
    width = len(rows[0]["trace"][0]) - 1
    x = np.zeros((len(rows), 10, width))
    valid = np.zeros(x.shape[:2], dtype=bool)
    y = np.zeros_like(valid)
    for i, row in enumerate(rows):
        for j, (move, *features) in enumerate(row["trace"]):
            x[i, j] = features
            valid[i, j] = True
            y[i, j] = move == row["human"]
    return x, valid, y


def probabilities(x, valid, weights):
    scores = np.where(valid, x @ weights, -np.inf)
    p = np.exp(scores - scores.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


def fit(x, valid, y, ridge):
    # A move outside MultiPV is a miss in evaluation, but has no trainable rank.
    keep = y.any(axis=1)
    x, valid, y = x[keep], valid[keep], y[keep]
    print("training games in pool", len(x))
    k = x.shape[-1]
    weights = np.zeros(k)
    for _ in range(25):
        p = probabilities(x, valid, weights)
        grad = np.einsum("ij,ijk->k", p - y, x) + ridge * weights
        means = np.einsum("ij,ijk->ik", p, x)
        flat = x.reshape(-1, k)
        hessian = flat.T @ (p.reshape(-1, 1) * flat) - means.T @ means + ridge * np.eye(k)
        step = np.linalg.solve(hessian, grad)
        weights -= step / max(1., np.linalg.norm(step) / 2)
        if np.linalg.norm(step) < 1e-7:
            break
    return weights


def report(x, valid, y, weights):
    p = probabilities(x, valid, weights)
    ranks = np.take_along_axis(y, np.argsort(-p, axis=1, kind="stable"), axis=1)
    print("top1", ranks[:, 0].sum(), "top3", ranks[:, :3].sum(),
          "MRR", (ranks / np.arange(1, 11)).sum() / len(x),
          "conditional NLL", -np.log(p[y]).mean())


if __name__ == "__main__":
    train = dataset("train")
    dev = dataset("dev")
    weights = fit(*train, ridge=20)
    print(weights)
    report(*dev, weights)
    Path("data/ranker.txt").write_text(", ".join(f"{v:.9f}" for v in weights))
