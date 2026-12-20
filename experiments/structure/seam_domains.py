"""Exact bottleneck feasibility for a finite set of outlines at each panel slot."""

from collections import defaultdict, deque

import numpy as np


def costs(kind, a, b, value=None):
    if kind == "seam_equal":
        return np.abs(a - b)
    if kind == "ease":
        return np.maximum(0, np.maximum(a / (1 + value) - b, b - a))
    if kind == "gather":
        return np.abs(a / value - b)
    raise ValueError("Unknown command")


def factors(lengths, ops):
    tables = {}
    local = []
    for op in ops:
        (i, x), (j, y) = op[1:3]
        a, b = lengths[i][:, x], lengths[j][:, y]
        if i != j:
            a, b = a[:, None], b[None, :]
        c = costs(op[0], a, b, *op[3:])
        if not np.isfinite(c).all():
            raise ValueError("Invalid residual")
        local.append(float(c.min()))
        if j < i:
            i, j, c = j, i, c.T
        tables[i, j] = np.maximum(tables.get((i, j), 0), c)
    return tables, local


def feasible(counts, tables, limit):
    domains = {k: np.arange(n) for k, n in counts.items()}
    neighbors = defaultdict(list)
    compat = {}
    for (i, j), c in tables.items():
        if i == j:
            domains[i] = np.flatnonzero(c <= limit)
        elif np.max(c) > limit:
            compat[i, j] = c <= limit
            compat[j, i] = compat[i, j].T
            neighbors[i].append(j)
            neighbors[j].append(i)
    if not all(len(x) for x in domains.values()):
        return None

    def solve(d, queue):
        while queue:
            i, j = queue.popleft()
            ok = compat[i, j][np.ix_(d[i], d[j])].any(axis=1)
            if not ok.all():
                d[i] = d[i][ok]
                if not len(d[i]):
                    return None
                queue.extend((k, i) for k in neighbors[i] if k != j)
        # If every remaining relation is a full rectangle any surviving tuple works.
        active = set()
        for (i, j), c in compat.items():
            if i < j and not c[np.ix_(d[i], d[j])].all():
                active.update((i, j))
        if not active:
            return {i: int(x[0]) for i, x in d.items()}
        p = min(active, key=lambda i: (len(d[i]), -len(neighbors[i]), i))
        if len(d[p]) < 2:
            raise ValueError("Unpropagated singleton")
        # Values inducing the same domains on every neighbor are interchangeable.
        tried = set()
        for x in d[p]:
            key = tuple(compat[p, j][x, d[j]].tobytes() for j in neighbors[p])
            if key in tried:
                continue
            tried.add(key)
            copy = d.copy()
            copy[p] = np.array([x])
            result = solve(copy, deque((j, p) for j in neighbors[p]))
            if result is not None:
                return result
        return None

    return solve(domains, deque(compat))


def maximum(tables, ids):
    return float(
        max(c[ids[i]] if i == j else c[ids[i], ids[j]] for (i, j), c in tables.items())
    )


def optimize(lengths, ops):
    tables, local = factors(lengths, ops)
    counts = {i: len(v) for i, v in lengths.items()}
    block = float(max(t.min() for t in tables.values()))
    upper = maximum(tables, dict.fromkeys(counts, 0))
    grid = np.unique(np.concatenate([v.ravel() for v in tables.values()]))
    lo, hi = map(int, np.searchsorted(grid, [block, upper]))
    while lo < hi:
        mid = (lo + hi) // 2
        if feasible(counts, tables, grid[mid]) is None:
            lo = mid + 1
        else:
            hi = mid
    val = float(grid[lo])
    x = feasible(counts, tables, val)
    if (
        x is None
        or maximum(tables, x) != val
        or (lo and feasible(counts, tables, grid[lo - 1]) is not None)
    ):
        raise ValueError("Optimum not certified")
    return {
        "local": max(local),
        "block": block,
        "joint": val,
        "picks": x,
        "impossible": sum(v > 3 for v in local),
        "stitches": len(local),
    }
