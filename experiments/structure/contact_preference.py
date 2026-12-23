"""Represent local disagreements between actual competing garment assemblies."""

import math
from collections import defaultdict

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import expit

from experiments.structure import port_shadow as shadow
from experiments.structure.neighborhood_exact import Refined

model = shadow.model
KINDS = ("total", "slot", "pair", "roles")
BASE = 9 + 6 * len(KINDS)


def graph_id(c, obj):
    return c.graph_id(obj["slots"], [(a[0], b[0]) for a, b, _ in obj["stitches"]])


def representatives(row):
    if not row["items"]:
        return [], None
    old = row["old"]
    ordered = sorted(
        range(len(row["items"])), key=lambda i: (-row["items"][i]["score"], i != old, i)
    )
    if ordered[0] != old:
        raise ValueError("Not S73 winner")
    cat = Refined()
    keep = {}
    for i in ordered:
        key = graph_id(cat, row["items"][i]["plan"])
        keep.setdefault(key, i)
    return list(keep.values()), cat


def events(d):
    # Both endpoints contribute to a neighborhood. Count each physical seam once.
    out = {}
    bundles = defaultdict(list)
    for p, v in d.items():
        out["slot", p] = tuple(sorted(e[1] for e in v if e[1]))
        for (a, b, i, _flip, c), _, rev in model.contacts(p, v):
            if not rev:
                bundles[a, b].append((i, c))
    for key, roles in bundles.items():
        out["pair", key] = len(roles)
        out["roles", key] = tuple(c for _, c in sorted(roles))
    out["total", 0] = (len(d), sum(map(len, bundles.values())))
    return out


def from_plan(plan):
    panels, _ = model.extract(shadow.src.reader.drawing.skeleton(plan))
    return events(panels)


class Evidence:
    def __init__(self, raw, w, sim):
        queries, n = w.shape
        if sim.shape != w.shape or not np.allclose(w.sum(1), 1):
            raise ValueError("Invalid kernel")
        self.k = min(64, n)
        nearest = np.argsort(-sim, axis=1, kind="stable")[:, : self.k]
        neighbors = csr_matrix(
            (
                np.ones(nearest.size),
                (np.repeat(np.arange(queries), self.k), nearest.ravel()),
            ),
            shape=(queries, n),
        )
        layouts = [{} for _ in range(n)]
        for (p, v), ids in raw.items():
            for i in ids:
                if p in layouts[i]:
                    raise ValueError("Duplicate slot")
                layouts[i][p] = v
        self.lookup = {}
        indices = []
        ptr = [0]
        for panels in layouts:
            e = events(panels)
            for key, value in e.items():
                for token in ((key, value), (key, None)):
                    indices.append(self.lookup.setdefault(token, len(self.lookup)))
            ptr.append(len(indices))
        x = csr_matrix(
            (np.ones(len(indices)), indices, ptr), shape=(n, len(self.lookup))
        )
        self.freq = np.asarray(x.sum(0)).ravel()
        self.ridge = x.T.tocsr() @ w.T
        self.near = (neighbors @ x).T.toarray()
        self.n = n

    def value(self, key, state, i):
        j = self.lookup.get((key, state))
        a, b, c = (
            (0, 0, 0)
            if j is None
            else (self.freq[j], self.ridge[j, i], self.near[j, i])
        )
        if state is None:
            a, b, c = self.n - a, 1 - b, self.k - c
        return math.log1p(a), b, math.log1p(c)


def evidence(features, tower, cells, paired, train):
    if train:
        n = shadow.FIT
        grid, regions = shadow.inputs(features, tower, cells)
        k = shadow.vis.x.kernel(shadow.normalize(grid, n), 6)
        k += shadow.vis.x.kernel(shadow.normalize(regions, n), 4)
        k *= 0.5
        del grid, regions
    else:
        n = 10000
        k = model.image.kernel(features, tower, cells, n)
    w = model.image.weights(k, np.arange(n), np.arange(n, len(k)))
    raw, _ = model.train(paired, n)
    return Evidence(raw, w, k[n:, :n])


def pool(v):
    if not v:
        return [0.0] * 5
    return [
        math.fsum(v),
        math.fsum(v) / len(v),
        min(v),
        max(v),
        sum(x > 0 for x in v) / len(v),
    ]


def vector(e, anchor, regret, rank, bank, i):
    p, s = e["total", 0]
    a, b = anchor["total", 0]
    base = [
        regret,
        math.log1p(rank),
        int(rank == 0),
        p,
        s,
        p - a,
        s - b,
        abs(p - a),
        abs(s - b),
    ]
    local = []
    delta = {k: ([], [], []) for k in KINDS}
    for key in sorted(e.keys() | anchor.keys()):
        x, y = e.get(key), anchor.get(key)
        if x == y:
            continue
        for bucket, v, u in zip(
            delta[key[0]], bank.value(key, x, i), bank.value(key, y, i), strict=True
        ):
            bucket.append(v - u)
    for freq, ridge, near in delta.values():
        base.extend([len(freq), *pool(freq)])
        local.extend(pool(ridge) + pool(near))
    if len(base) != BASE:
        raise ValueError("Wrong layout")
    return base + local


def matrix(row, indices, bank, i):
    layouts = [from_plan(row["items"][j]["plan"]) for j in indices]
    return np.round(
        np.array(
            [
                vector(
                    e,
                    layouts[0],
                    (row["items"][j]["score"] - row["items"][indices[0]]["score"])
                    / 1e9,
                    r,
                    bank,
                    i,
                )
                for r, (j, e) in enumerate(zip(indices, layouts, strict=True))
            ],
            float,
        ),
        9,
    )


def differences(rows, width):
    blocks = []
    weights = []
    for x, positive in rows:
        negatives = [i for i in range(len(x)) if i != positive]
        if not negatives or not 0 <= positive < len(x):
            raise ValueError("Uninformative")
        blocks.append(x[positive, :width] - x[negatives, :width])
        w = np.full(len(negatives), 0.5 / len(negatives))
        w[0] += 0.5
        weights.append(w)
    return np.vstack(blocks), np.concatenate(weights)


def fit(rows, width):
    d, w = differences(rows, width)
    scale = np.sqrt(w @ (d * d) / w.sum()).clip(0.01)
    d = d / scale

    def fun(beta):
        u = d @ beta
        return w @ np.logaddexp(0.0, -u) + 0.5 * (beta @ beta), beta - d.T @ (
            w * expit(-u)
        )

    r = minimize(
        fun,
        np.zeros(width),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 2000, "ftol": 1e-13, "gtol": 1e-7},
    )
    if not r.success or not np.isfinite(r.fun):
        raise RuntimeError(str(r.message))
    return {
        "coef": (r.x / scale).tolist(),
        "rms": scale.tolist(),
        "loss": float(r.fun),
        "iterations": int(r.nit),
        "max_gradient": float(abs(r.jac).max()),
        "pairs": len(w),
    }


def train(rows):
    rng = np.random.default_rng(1212)
    shuffled = [(x, int(rng.integers(len(x)))) for x, _ in rows]
    return {
        "base": fit(rows, BASE),
        "local": fit(rows, rows[0][0].shape[1]),
        "shuffle": fit(shuffled, rows[0][0].shape[1]),
    }
