"""Calibrate image regions for each panel without exposing its graph family."""

from collections import defaultdict

import numpy as np
from scipy.sparse import csr_matrix

from experiments.structure import port_neighborhood as topology
from experiments.structure import ring_credit as ring

model = ring.model
beam = ring.beam
REGIONS = ("global", "upper", "lower")
ARMS = ("global", "shared", "random", "group", "shift")


def split(keys):
    groups = defaultdict(list)
    for j, k in enumerate(keys):
        groups[k].append(j)
    if len(groups) < 3:
        raise ValueError("Too few distinct families")
    fold = np.empty(len(keys), dtype=int)
    sizes = [0, 0, 0]
    for ids in sorted(groups.values(), key=lambda v: (-len(v), v[0])):
        a = sizes.index(min(sizes))
        fold[ids] = a
        sizes[a] += len(ids)
    return {"group": fold, "random": np.random.default_rng(1224).permutation(fold)}


def labels(raw, ids):
    panels = [{} for _ in ids]
    where = {i: j for j, i in enumerate(ids)}
    slots = set()
    for (p, v), rows in raw.items():
        slots.add(p)
        signature = tuple(sorted(e[1] for e in v if e[1]))
        for i in rows:
            if i in where:
                d = panels[where[i]]
                if p in d:
                    raise ValueError("Duplicate slot")
                d[p] = signature
    keys = [tuple(sorted(topology.tokens(tuple(sorted(v.items()))))) for v in panels]
    targets = {}
    for p in sorted(slots):
        index = {}
        targets[p] = np.array([index.setdefault(v.get(p), len(index)) for v in panels])
    return targets, keys


def kernel(x, y, region):
    if region != "global":
        j = {"upper": 0, "lower": 1}[region]
        x = np.split(x, 2, axis=1)[j]
        y = np.split(y, 2, axis=1)[j]
    scale = 1 if region == "global" else 2
    fn = model.image.vis.x.kernel
    k = fn(x, 6 // scale)
    k += fn(y, 4 // scale)
    return k * 0.5


def crossfit(k, fold):
    w = np.zeros_like(k, dtype=float)
    for j in range(3):
        train = np.flatnonzero(fold != j)
        query = np.flatnonzero(fold == j)
        if not len(query) or not len(train):
            raise ValueError("Empty fold")
        w[np.ix_(query, train)] = model.image.weights(k, train, query)
    return w


def gram(weights, target):
    n = len(target)
    y = csr_matrix(
        (np.ones(n), (np.arange(n), target)), shape=(n, int(max(target)) + 1)
    )
    # The sparse label matrix also contains absence as a class.
    residuals = np.array([(y.T @ w.T - y.T.toarray()).ravel() for w in weights])
    return residuals @ residuals.T


def simplex(g):
    """Minimize w' G w + ||w-e0||^2 on a three-entry simplex."""
    h = g + np.eye(3)
    e = np.array([1.0, 0.0, 0.0])
    best = None
    for mask in range(1, 8):
        sel = [j for j in range(3) if mask & (1 << j)]
        a = h[np.ix_(sel, sel)]
        b = e[sel]
        ones = np.ones(len(sel))
        v = np.linalg.solve(a, b)
        u = np.linalg.solve(a, ones)
        z = v + u * ((1 - v.sum()) / u.sum())
        if z.min() < -1e-10:
            continue
        w = np.zeros(3)
        w[sel] = np.maximum(z, 0)
        w /= w.sum()
        loss = float(w @ g @ w + np.sum((w - e) ** 2))
        if best is None or loss < best[0]:
            best = loss, w
    return best[1]


def calibrate(grams):
    names = sorted(grams["group"])
    shared = simplex(sum(grams["group"][p] for p in names))
    out = {
        "global": {p: np.array([1.0, 0.0, 0.0]) for p in names},
        "shared": dict.fromkeys(names, shared),
    }
    for method in ("random", "group"):
        out[method] = {p: simplex(grams[method][p]) for p in names}
    return out


def train(features, paired, tower, cells, smoke):
    n, size = (128, 96) if smoke else (10000, 4096)
    raw, bank = model.train(paired, n)
    x, y = model.image.vis.load(features, tower, cells, n, smoke)
    sample = np.random.default_rng(1223).permutation(n)[:size]
    targets, keys = labels(raw, sample)
    folds = split(keys)
    print("families", n, len(set(keys)), np.bincount(folds["group"]), flush=True)
    weights = {m: [] for m in folds}
    fits = []
    for region in REGIONS:
        k = kernel(x, y, region)
        u = k[np.ix_(sample, sample)]
        for name, fold in folds.items():
            weights[name].append(crossfit(u, fold))
        del u
        full = model.image.weights(k, np.arange(n), np.arange(n, len(k)))
        del k
        if smoke and region == "global":
            control = model.image.kernel(features, tower, cells, n)
            if not np.allclose(
                full,
                model.image.weights(control, np.arange(n), np.arange(n, len(control))),
                rtol=1e-9,
                atol=1e-10,
            ):
                raise ValueError("Kernel drift")
        options = sorted({(p, model.untyped(v)) for p, v in raw})
        z = ring.fit(raw, full, options)["plain"]
        fits.append(z)
        print("fit", region, z.shape, flush=True)
    grams = {m: {p: gram(w, t) for p, t in targets.items()} for m, w in weights.items()}
    mix = calibrate(grams)
    detail = {
        "sample": sample.tolist(),
        "families": len(set(keys)),
        "folds": {m: f.tolist() for m, f in folds.items()},
        "weights": {m: {p: w.tolist() for p, w in d.items()} for m, d in mix.items()},
        "gram": {m: {p: z.tolist() for p, z in d.items()} for m, d in grams.items()},
    }
    return bank, options, combine(options, fits, mix), detail


def combine(opts, fits, mix):
    scores = {}
    for m, weights in mix.items():
        w = np.stack([weights[p] for p, _ in opts], axis=1)
        scores[m] = np.round(sum(v * r for v, r in zip(fits, w, strict=True)), 9)
    if not np.array_equal(scores["global"], fits[0]):
        raise ValueError("Global score drift")
    scores["shift"] = np.roll(scores["group"], len(scores["group"]) // 2, axis=0)
    return scores


def decoder(options, scores):
    states, _, pairs = beam.search.factorize(options)
    signatures = [beam.cycle(v) for _, v in options] + [None] * len(states)
    factors = states, signatures, pairs
    prices = {m: beam.search.prices(scores[m], factors) for m in ARMS[:-1]}
    prices["shift"] = np.roll(prices["group"], len(prices["group"]) // 2, axis=0)

    def example(i, bank):
        out = {}
        for m in ARMS:
            ranked, visits, stopped = beam.search.search(
                factors, scores[m][i], prices[m][i], k=4, limit=20000
            )
            plans = []
            for score, ids in ranked:
                plan = model.assemble([options[j] for j in ids], bank, False)
                plans.append({"plan": plan, "score": score})
            out[m] = {"plans": plans, "nodes": visits, "limit": int(stopped)}
        return out

    return example
