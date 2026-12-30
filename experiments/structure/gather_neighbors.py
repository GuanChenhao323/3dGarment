"""Refine failed numerical gather requests within the initial drawing's motion box."""

from itertools import product

import numpy as np
from guard_cut_geometry import failures, move
from refine_directed_ease import displacement
from scipy.optimize import linprog
from solve_local_seam_graph import residual, vertices

from sewable.core.geometry import Arc
from sewable.solver import SolverConfig
from sewable.solver.solve import _degenerate_edges


def targets(p, ops):
    return [j for j, op in enumerate(ops) if op[0] == "gather" and residual(p, op) > 3]


def outside(ops, ids):
    return [tuple(a) for j, op in enumerate(ops) if j not in ids for a in op[1:3]]


def changes(p, q, refs):
    return [abs(p.edge(r).length() - q.edge(r).length()) for r in refs]


def proposal(raw, p, ops, ids, protect):
    fixed = {
        k
        for name, t in p.panels.items()
        for i, e in enumerate(t.edges)
        if isinstance(e, Arc)
        for k in vertices(p, (name, i))
    }
    movable = {k for j in ids for a in ops[j][1:3] for k in vertices(p, a)} - fixed
    if not movable:
        return {}
    ix = {k: 2 * j for j, k in enumerate(sorted(movable))}
    n = 2 * len(ix)
    size = 2 * n + len(ids)
    rows = []
    limits = []

    def add(g, limit, slack=None):
        row = np.zeros(size)
        row[:n] = g
        row[n : 2 * n] = -g
        if slack is not None:
            row[2 * n + slack] = -1
        rows.append(row)
        limits.append(limit)

    for k, i in ix.items():
        for s in product((-1, 1), repeat=2):
            g = np.zeros(n)
            g[i : i + 2] = s
            add(g, max(0, 10 - np.dot(s, displacement(raw, p, k))))

    def derivative(a):
        g = np.zeros(n)
        ref = tuple(a)
        grad = p.edge(ref).length_grad()
        for k, d in zip(vertices(p, ref), (grad[0], grad[-1]), strict=True):
            if k in ix:
                i = ix[k]
                g[i : i + 2] += d
        return g

    for t, j in enumerate(ids):
        _, a, b, r = ops[j]
        gap = p.edge(tuple(a)).length() / r - p.edge(tuple(b)).length()
        diff = derivative(a) / r - derivative(b)
        add(diff, 2.99 - gap, t)
        add(-diff, 2.99 + gap, t)
    if protect:
        for ref in outside(ops, ids):
            if any(k in ix for k in vertices(p, ref)):
                g = derivative(ref)
                add(g, 0.25)
                add(-g, 0.25)
    fit = linprog(
        np.r_[np.full(2 * n, 0.02), np.ones(len(ids))],
        A_ub=rows,
        b_ub=limits,
        method="highs-ds",
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    d = fit.x[:n] - fit.x[n : 2 * n]
    return {
        k: d[i : i + 2] for k, i in ix.items() if np.linalg.norm(d[i : i + 2]) > 1e-8
    }


def refine(raw, p, ops, protect):
    ids = targets(p, ops)
    if not ids:
        return p, "idle"
    step = proposal(raw, p, ops, ids, protect)
    if not step:
        return p, "stationary"
    names = {v[0] for v in step}
    cut = failures(p, names)
    before = np.array([residual(p, x) for x in ops])
    for level in range(4):
        q = move(p, step, [list(step)], [level])
        if any(abs(displacement(raw, q, k)).sum() > 10.00001 for k in step):
            raise AssertionError("Raw displacement exceeds budget")
        if _degenerate_edges(q, SolverConfig().min_edge_mm, p):
            continue
        after = np.array([residual(q, x) for x in ops])
        if not np.isfinite(after).all() or np.any((before <= 3) & (after > 3)):
            continue
        if np.maximum(after[ids] - 3, 0).sum() + 1e-8 >= np.sum(before[ids] - 3):
            continue
        if protect and max(changes(p, q, outside(ops, ids)), default=0) > 0.5:
            continue
        if failures(q, names) - cut:
            continue
        return q, f"step_{level}"
    return p, "reverted"
