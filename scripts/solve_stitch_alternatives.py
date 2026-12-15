"""One slack per seam, shared by alternative requests in receiver millimetres."""

import numpy as np
from compare_visible_repairs import pair
from scipy.optimize import linprog
from solve_local_seam_graph import residual, vertices

from sewable.core.geometry import Arc
from sewable.solver import SolverConfig
from sewable.solver.solve import _degenerate_edges


def alternatives(pattern, first, second):
    keys = sorted(pair(s.a, s.b) for s in pattern.stitches)
    if len(set(keys)) != len(keys) or any(
        [pair(*op[1:3]) for op in ops] != keys for ops in (first, second)
    ):
        raise ValueError("Inconsistent stitch addresses")
    return [(a,) if a == b else (a, b) for a, b in zip(first, second, strict=True)]


def step(pattern, groups):
    fixed = {
        v
        for name, p in pattern.panels.items()
        for i, e in enumerate(p.edges)
        if isinstance(e, Arc)
        for v in vertices(pattern, (name, i))
    }
    active = {
        v
        for group in groups
        for op in group
        if residual(pattern, op) > 3
        for ref in op[1:3]
        for v in vertices(pattern, ref)
    } - fixed
    if not active:
        return {}
    index = {v: 2 * i for i, v in enumerate(sorted(active))}
    n = 2 * len(active)
    size = 2 * n + len(groups)
    rows = []
    rhs = []
    for i in index.values():
        row = np.zeros(size)
        row[i : i + 2] = row[n + i : n + i + 2] = 1
        rows.append(row)
        rhs.append(10.0)
    for j, group in enumerate(groups):
        for op in group:
            a, b = map(tuple, op[1:3])
            la, lb = pattern.edge(a).length(), pattern.edge(b).length()
            if op[0] == "gather":
                plus = minus = 1 / op[3]
            elif op[0] == "ease":
                plus, minus = 1 / (1 + op[3]), 1.0
            elif op[0] == "seam_equal":
                plus = minus = 1.0
            else:
                raise ValueError("Unknown request")
            for ca, cb in ((plus, -1.0), (-minus, 1.0)):
                row = np.zeros(size)
                for ref, w in ((a, ca), (b, cb)):
                    g = pattern.edge(ref).length_grad()
                    for key, grad in zip(
                        vertices(pattern, ref), (g[0], g[-1]), strict=True
                    ):
                        if key in index:
                            i = index[key]
                            row[i : i + 2] += w * grad
                row[n : 2 * n] = -row[:n]
                row[2 * n + j] = -1
                rows.append(row)
                rhs.append(2.99 - ca * la - cb * lb)
    fit = linprog(
        np.r_[np.full(2 * n, 0.02), np.ones(len(groups))],
        A_ub=rows,
        b_ub=rhs,
        method="highs-ds",
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    move = fit.x[:n] - fit.x[n : 2 * n]
    return {
        key: move[i : i + 2]
        for key, i in index.items()
        if np.linalg.norm(move[i : i + 2]) > 1e-8
    }


def solve(pattern, first, second):
    groups = alternatives(pattern, first, second)
    move = step(pattern, groups)
    if not move:
        return pattern

    def errors(p):
        return np.array(
            [
                [residual(p, a), residual(p, b)]
                for a, b in zip(first, second, strict=True)
            ]
        )

    def loss(z):
        return np.maximum(z.max(axis=1) - 2.99, 0).sum()

    before = errors(pattern)
    for scale in (1.0, 0.5, 0.25, 0.125):
        q = pattern.copy()
        for (name, i), delta in move.items():
            q.panels[name].vertices[i] += scale * delta
        for name in {k[0] for k in move}:
            q.panels[name].sync_edges()
        if _degenerate_edges(q, SolverConfig().min_edge_mm, pattern):
            continue
        after = errors(q)
        if not np.isfinite(after).all() or np.any((before <= 3) & (after > 3)):
            continue
        if loss(after) < loss(before):
            return q
    return pattern
