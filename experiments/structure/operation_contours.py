"""Continuous panel estimates from shared image neighbors with directed seam labels."""

import numpy as np

from sewable.gen.stitch_program import expand


def check(x):
    if not x:
        raise ValueError("Panel interpolation drift")


def labels(obj, codes):
    words = {p["name"]: [-1] * len(p["edges"]) for p in obj["panels"]}
    check(len(words) == len(obj["panels"]))
    for op in expand(obj, codes):
        for side, (k, j) in enumerate(op[1:3]):
            check(words[k][j] == -1)
            words[k][j] = {"seam_equal": 0, "ease": 1 + side, "gather": 3 + side}[op[0]]
    return {k: tuple(w) for k, w in words.items()}


def key(name, w):
    return name, tuple(n >= 0 for n in w)


def centered(x):
    return x - x.mean(axis=0)


def estimate(entries, order, word, base):
    if entries is None:
        return base, []
    ids, classes, coords = entries
    rank = order[ids]
    select = np.argsort(rank, kind="stable")[:16]
    z = coords[select]
    if word is None:
        weights = np.ones(len(z))
    else:
        dist = np.count_nonzero(classes[select] != word, axis=1)
        weights = np.exp2(-2.0 * dist)
    avg = np.average(z, axis=0, weights=weights)
    fitted = base + 0.5 * (avg - centered(base))
    check(
        np.max(abs(fitted.mean(0) - base.mean(0))) < 1e-7 and np.isfinite(fitted).all()
    )
    return fitted, ids[select].tolist()
