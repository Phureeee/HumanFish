"""Transfer board-feature coefficients from shallow search to depth eight."""
from pathlib import Path

import numpy as np

from fit_ranker import probabilities


def load(split):
    a = np.load(f"data/{split}-v4.npy", mmap_mode="r")
    if not a[:, 0, -2].all():
        raise ValueError(f"Incomplete {split} data")
    return a[:, :, :-2], a[:, :, -2].astype(bool), a[:, :, -1].astype(bool)


def fit(data, prior=None, strength=0):
    x, valid, y = data
    keep = y.any(axis=1)
    print("trainable", keep.sum(), "of", len(keep), flush=True)
    n = x.shape[-1]
    center = np.zeros(n)
    penalty = np.full(n, 20. if prior is not None else 60.)
    if prior is not None:
        # Search gaps, rank and their interactions depend on search depth.
        center[11:84] = prior[11:84]
        penalty[11:84] += strength
    weights = center.copy()
    for _ in range(18):
        grad = penalty * (weights - center)
        hess = np.diag(penalty)
        for idx in np.array_split(np.flatnonzero(keep), max(1, len(x)//4096)):
            batch = x[idx].astype(float)
            p = probabilities(batch, valid[idx], weights)
            grad += np.einsum("ij,ijk->k", p - y[idx], batch)
            means = np.einsum("ij,ijk->ik", p, batch)
            flat = batch.reshape(-1, n)
            hess += flat.T @ (p.reshape(-1, 1) * flat) - means.T @ means
        step = np.linalg.solve(hess, grad)
        weights -= step / max(1, np.linalg.norm(step) / 3)
        if np.linalg.norm(step) < 1e-6:
            break
    return weights


def metrics(data, weights):
    x, valid, y = data
    p = probabilities(x, valid, weights)
    ranked = np.take_along_axis(y, np.argsort(-p, axis=1, kind="stable"), axis=1)
    return dict(top1=int(ranked[:, 0].sum()), top3=int(ranked[:, :3].sum()),
                mrr=(ranked / np.arange(1, p.shape[1]+1)).sum().item()/len(x),
                nll=float(-np.log(p[y]).mean()))


if __name__ == "__main__":
    prior = fit(load("wide"))
    np.save("data/shallow.npy", prior)
    train, dev = load("train"), load("dev")
    candidates = []
    for strength in (0, 200, 1000):
        w = fit(train, prior, strength)
        stats = metrics(dev, w)
        print(strength, stats)
        candidates.append((stats["nll"], w))
    best = min(candidates, key=lambda item: item[0])[1]
    # Calibrate confidence only, keeping the ordering exactly the same.
    scales = np.linspace(0.8, 1.2, 81)
    scale = min(scales, key=lambda t: metrics(dev, best * t)["nll"])
    best *= scale
    print("confidence scale", scale, metrics(dev, best))
    Path("data/v4.txt").write_text(", ".join(f"{v:.9f}" for v in best))
