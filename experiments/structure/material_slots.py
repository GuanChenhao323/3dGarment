"""Learn conditional hit functions and assign at most two typed parameters."""

from collections import defaultdict
from functools import lru_cache

import numpy as np
from fit_stitch_address_table import predict, swap, vote
from mate_image_features import parts, validate
from paired_endpoint import locked
from predict_stitch_program import digest
from prepare_anonymous import declaration
from probe_mate_length import curve
from scipy.spatial.distance import pdist, squareform
from visual_gather_votes import FEATURES, PAIRING, weights

from experiments.structure import evaluate_walk as base
from experiments.structure import sewn_addresses as core
from experiments.structure.paired_walk import named_keys

GRID = {
    "ease": np.r_[np.arange(51) / 500, np.arange(5, 21) / 40],
    "gather": np.geomspace(1.1, 3, 161),
}
VALUES = [None] + [(k, float(x)) for k, a in GRID.items() for x in a]
ROWS = {
    "ease": np.arange(1, len(GRID["ease"]) + 1),
    "gather": np.arange(1 + len(GRID["ease"]), len(VALUES)),
}
MODES = (
    "ordinal",
    "port",
    "select",
    "gg",
    "eg",
    "adaptive",
    "free",
    "frequency",
    "rotation",
)
DIM = 192


def features(path, n, test):
    meta = locked(path / "done.json", FEATURES)
    proto = locked(path / "protocol.json", meta["source"])
    if proto["paired"] != PAIRING or proto["pilot"] or proto["block"] != 128:
        raise ValueError("Feature origin drift")

    def stack(split, total, limit):
        chunks = []
        for i, p in parts(path, split, total):
            if i >= limit:
                break
            info = locked(p.with_suffix(".json"), meta["files"][p.name])
            if info["stamp"] != meta["source"] or info["features"] != digest(p):
                raise ValueError("Wrong feature block")
            chunks.append(validate(p, min(128, total - i)))
        return np.concatenate(chunks)[:limit].astype(float)

    data = stack("train", 10000, min(10000, n + test))
    train = data[:n]
    q = data[n:] if n < 10000 else stack("val", 500, test)
    mean = train.mean(0)
    sd = train.std(0).clip(0.01)
    projection = np.random.default_rng(1212).standard_normal((train.shape[1], DIM))

    def encode(x):
        a = ((x - mean) / sd).clip(-5, 5) @ projection
        norms = np.linalg.norm(a, axis=1, keepdims=True)
        if np.any(norms <= 0) or not np.isfinite(a).all():
            raise ValueError("Bad projection")
        return a / norms

    if len(q) != test:
        raise ValueError("Query width")
    return encode(train), encode(q)


def fit(paired, n):
    tables = [defaultdict(list) for _ in range(3)]
    groups = defaultdict(list)
    total = 0
    for i, _, g in base.rows(paired, "program", 0, n):
        panels = {p["name"]: p for p in g["panels"]}
        obj = core.ordinal(g)[0]
        for levels, op, (a, b, _) in zip(
            named_keys(obj), g["relations"], g["stitches"], strict=True
        ):
            total += 1
            c, z, _ = declaration(op)
            value = length = 0.0
            if op:
                value = op[2]
                p, j = (a, b)[1 - op[1]]
                length = float(curve(panels[p], j).length())
                if not 0 <= length < float("inf"):
                    raise ValueError("Bad receiver")
            for d, k, rev, tie in levels:
                if tie:
                    continue
                label = swap(c) if rev else c
                tables[d][k].append((label, z))
                if d < 2:
                    groups[d, k].append((i - 1, label, value, length))
    if n == 10000 and total != 301662:
        raise ValueError("Training denominator")
    lookup = [{k: [[0, 0], vote(v)] for k, v in t.items()} for t in tables]
    return lookup, {k: np.array(v) for k, v in groups.items() if len(v) >= 16}, total


def prepare(graph, lookup, groups):
    g = core.ordinal(graph)[0]
    commands = predict(g, lookup)[0]["procedure"]
    keys = []
    for row in named_keys(g):
        keys.append(
            next(((d, k, rev) for d, k, rev, tie in row[:2] if (d, k) in groups), None)
        )
    return commands, keys


def regress(train, x, queries):
    """Fit a unit-penalty ridge map once, without a matrix of candidate targets."""
    vec = train[x[:, 0].astype(int)]
    q = np.stack(queries)
    return weights(vec, q).T


def score_row(x, w, ops, rev):
    # Return three policies (aligned, mean, rotated) for each original or new offer.
    score = np.full((3, 2 + len(VALUES)), -np.inf)
    sides = np.full_like(score, -1, dtype=int)
    labels = x[:, 1]
    for j, op in enumerate(ops):
        if not op:
            score[:, j] = w[:, labels == 0].sum(axis=1)
            continue
        kind, side, amount = op
        label = (1 if kind == "ease" else 3) + (side ^ int(rev))
        subset = labels == label
        idx = ROWS[kind] + 2
        values = np.r_[amount, GRID[kind]]
        t = x[subset, 2, None]
        L = x[subset, 3, None]
        y = np.abs(values - t) * L <= 3 * (t + int(kind == "ease"))
        v = np.round(w[:, subset] @ y.astype(float), 10)
        score[:, j] = v[:, 0]
        take = v[:, 1:] > score[:, idx]
        score[:, idx] = np.maximum(score[:, idx], v[:, 1:])
        sides[:, idx] = np.where(take, side, sides[:, idx])
    return np.round(score, 10), sides


def score_bank(requests, train, q, groups):
    index = defaultdict(list)
    for i, item in enumerate(requests):
        for j, addr in enumerate(item["keys"]):
            if addr is not None and item["offers"][j] != [0, 0]:
                index[addr[:2]].append((i, j, addr[2]))
    for key, targets in index.items():
        x = groups[key]
        for start in range(0, len(targets), 128):
            block = targets[start : start + 128]
            queries = [q[k] for i, _, _ in block for k in (i, (i + 1) % len(q))]
            w = regress(train, x, queries)
            freq = np.full(len(x), 1 / len(x))
            for h, (i, j, rev) in enumerate(block):
                req = requests[i]
                req["scores"][j] = score_row(
                    x, np.stack((w[2 * h], freq, w[2 * h + 1])), req["offers"][j], rev
                )


@lru_cache(maxsize=1)
def pairs():
    u, v = np.triu_indices(len(VALUES), 1)
    # Singletons precede pairs. Index zero is the option to leave values alone.
    u = np.r_[0, u]
    v = np.r_[0, v]
    e = len(GRID["ease"])
    return (
        u,
        v,
        {
            "adaptive": np.ones(len(u), bool),
            "gg": ((u == 0) | (u > e)) & ((v == 0) | (v > e)),
            "eg": (u == 0) | ((u <= e) & (v > e)),
        },
    )


def optimize(gain, modes):
    if not gain.shape[1] or gain.max() == 0:
        return {m: [] for m in modes}
    # Integer rounding at 1e-10 makes tied objectives insensitive to summation order.
    z = np.rint(gain * 1e10)
    if not np.isfinite(z).all() or z.max() * z.shape[1] * 4 >= 2**53:
        raise ValueError("Score precision exceeded")
    u, v, mask = pairs()
    sums = z.sum(1)
    obj = sums[u] + sums[v] + squareform(pdist(z, "cityblock"))[u, v]
    result = {}
    for m in modes:
        j = int(np.where(mask[m], obj, -1).argmax())
        result[m] = [int(k) for k in (u[j], v[j]) if k]
    return result


def decode(item):
    offers = item["offers"]
    keys = sorted(item["scores"])

    def basic(j):
        return {
            "ops": [v[j] for v in offers],
            "slots": [],
            "binding": [-1] * len(offers),
        }

    out = {"ordinal": basic(0), "port": basic(1)}
    for h, methods in enumerate(
        (("gg", "eg", "adaptive"), ("frequency",), ("rotation",))
    ):
        if not keys:
            for m in (*methods, *(("select", "free") if h == 0 else ())):
                out[m] = basic(0)
            continue
        a = np.stack([item["scores"][j][0][h] for j in keys]).T
        top = a[:2].argmax(0)
        old = a[:2].max(0)
        gain = np.maximum(0, a[2:] - old)
        gain[0] = 0
        slots = optimize(gain, methods if h == 0 else ("adaptive",))
        if h:
            slots = {methods[0]: slots["adaptive"]}
        else:
            slots["select"] = []
            slots["free"] = sorted(set(gain.argmax(0).tolist()) - {0})
        for m, selected in slots.items():
            result = basic(0)
            used = []
            for col, j in enumerate(keys):
                op = offers[j][top[col]]
                if selected:
                    z = selected[int(gain[selected, col].argmax())]
                    if gain[z, col] > 5e-11:
                        kind, val = VALUES[z]
                        side = int(item["scores"][j][1][h, z + 2])
                        if side not in (0, 1) or [kind, side] not in [
                            o[:2] for o in offers[j] if o
                        ]:
                            raise ValueError("Invented a role")
                        op = [kind, side, val]
                        if z not in used:
                            used.append(z)
                        result["binding"][j] = used.index(z)
                result["ops"][j] = op
            result["slots"] = [list(VALUES[z]) for z in used]
            out[m] = result
    return out
