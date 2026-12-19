"""Joint acceptance of shared instructions in co-occurring training designs."""

from functools import reduce

import numpy as np
from predict_interval_neighbors import sweep
from scipy.special import softmax
from tied_bundles import first
from torch.nn.functional import normalize

POLICIES = ("independent", "tied", "joint", "fixed", "sum", "shift", "uniform")


def align(group, obs):
    tables = []
    for h in group:
        rows = obs[h]
        order = rows[:, 1].argsort()
        if np.any(np.diff(rows[order, 1]) <= 0):
            raise ValueError("Duplicate member per design")
        tables.append(rows[order])
    ids = reduce(np.intersect1d, [r[:, 1] for r in tables])
    return ids.astype(int), np.stack([r[np.searchsorted(r[:, 1], ids)] for r in tables])


def weights(group, ids, i, emb):
    x, q, g = emb
    sims = []
    for h in group:
        keys = normalize(x[ids] * g[h], dim=-1)
        query = normalize(q[[i, (i + 250) % 500]] * g[h], dim=-1)
        sims.append(
            np.einsum("ik,jk->ij", query.numpy(), keys.numpy(), optimize=False).astype(
                float
            )
        )
    return np.vstack(
        [
            softmax(np.mean(sims, axis=0) * 10, axis=1),
            np.full((1, len(ids)), 1 / len(ids)),
        ]
    )


def curve(rows, labels, left, right, median, w, joint):
    consistent = (rows[:, :, 2] == np.asarray(labels)[:, None]).all(0)
    lo = np.maximum(left, rows[:, consistent, 4])
    hi = np.minimum(right, rows[:, consistent, 5])
    ww = w[:, consistent]
    if joint:
        lo, hi = lo.max(0), hi.min(0)
    else:
        n = len(rows)
        lo, hi = lo.ravel(), hi.ravel()
        ww = np.tile(ww[:1], (1, n)) / n
    ok = lo <= hi
    if not ok.any():
        return None
    return sweep(lo[ok], hi[ok], ww[:, ok], median)


def choose(block, rows, w, domains):
    members, states = block["members"], block["states"]
    old = block["choices"]
    curves = []
    sums = []
    for labels in states:
        d = [domains[h, j] for h, j in zip(members, labels, strict=True)]
        left = max(x[1] for x in d)
        right = min(x[2] for x in d)
        median = float(np.clip(np.median([x[3] for x in d]), left, right))
        args = rows, labels, left, right, median, w
        curves.append(curve(*args, True))
        sums.append(curve(*args, False))
    fixed = states.index([j for j, _ in old["tied"]])

    def best(values, mode, index=None):
        if index is None:
            index = first([a[0][mode] if a is not None else -1 for a in values])
        if values[index] is None:
            return old["tied"]
        return [[j, float(values[index][1][mode])] for j in states[index]]

    decisions = {
        "independent": old["independent"],
        "tied": old["tied"],
        "joint": best(curves, 0),
        "fixed": best(curves, 0, fixed),
        "sum": best(sums, 0),
        "shift": best(curves, 1),
        "uniform": best(curves, 2),
    }
    return {
        "members": members,
        "states": states,
        "choices": decisions,
        "common": rows.shape[1],
        "fallback": int(all(c is None for c in curves)),
        "fixed_fallback": int(curves[fixed] is None),
        "sum_fallback": int(all(c is None for c in sums)),
    }
