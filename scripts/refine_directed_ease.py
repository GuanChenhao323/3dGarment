"""Optional post-step on predicted ease edges within the ORIGINAL vertex budget."""

import itertools

import numpy as np
from guard_cut_geometry import failures, move
from scipy.optimize import linprog
from solve_local_seam_graph import residual, vertices

from sewable.core.geometry import Arc
from sewable.solver import SolverConfig
from sewable.solver.solve import _degenerate_edges


def displacement(origin, p, key):
    name, i = key
    return p.panels[name].vertices[i] - origin.panels[name].vertices[i]


def propose(origin, p, ops, before):
    fixed = {
        v
        for name, t in p.panels.items()
        for i, e in enumerate(t.edges)
        if isinstance(e, Arc)
        for v in vertices(p, (name, i))
    }
    active = sorted(
        {
            v
            for op, r in zip(ops, before, strict=True)
            if op[0] == "ease" and r > 1
            for ref in op[1:3]
            for v in vertices(p, ref)
        }
        - fixed
    )
    if not active:
        return {}
    ix = {v: 2 * j for j, v in enumerate(active)}
    n = 2 * len(active)
    size = 2 * n + len(ops)
    A = []
    b = []

    def add(row, limit):
        A.append(row)
        b.append(limit)

    for v, i in ix.items():
        # L1 constraint on the total displacement, including the original solve.
        for s in itertools.product((-1, 1), repeat=2):
            row = np.zeros(size)
            row[i : i + 2] = s
            row[n + i : n + i + 2] = -np.array(s)
            add(row, 10 - np.dot(s, displacement(origin, p, v)))
    for j, (op, old) in enumerate(zip(ops, before, strict=True)):
        kind = op[0]
        a, bref = map(tuple, op[1:3])
        la, lb = (p.edge(r).length() for r in (a, bref))
        ratio = op[3] if kind == "gather" else 1.0
        upper = 1 + op[3] if kind == "ease" else ratio
        cap = 0.99 if kind == "ease" else max(2.99, old)
        for ca, cb in ((1 / upper, -1.0), (-1 / ratio, 1.0)):
            row = np.zeros(size)
            for ref, w in ((a, ca), (bref, cb)):
                g = p.edge(ref).length_grad()
                for key, grad in zip(vertices(p, ref), (g[0], g[-1]), strict=True):
                    if key in ix:
                        i = ix[key]
                        row[i : i + 2] += w * grad
            row[n : 2 * n] = -row[:n]
            row[2 * n + j] = -1
            add(row, cap - ca * la - cb * lb)
    fit = linprog(
        np.r_[np.full(2 * n, 0.02), np.ones(len(ops))],
        A_ub=A,
        b_ub=b,
        method="highs-ds",
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    d = fit.x[:n] - fit.x[n : 2 * n]
    return {
        k: d[i : i + 2] for k, i in ix.items() if np.linalg.norm(d[i : i + 2]) > 1e-8
    }


def refine(origin, p, ops):
    before = np.array([residual(p, op) for op in ops])
    ease = np.array([op[0] == "ease" for op in ops], dtype=bool)
    if not np.any(ease & (before > 1)):
        return p
    step = propose(origin, p, ops, before)
    if not step:
        return p
    touched = {v[0] for v in step}
    initial = failures(p, touched)
    for level in range(4):
        q = move(p, step, [list(step)], [level])
        if any(np.abs(displacement(origin, q, k)).sum() > 10.00001 for k in step):
            raise ValueError("Cumulative movement exceeded")
        if (
            _degenerate_edges(q, SolverConfig().min_edge_mm, p)
            or failures(q, touched) - initial
        ):
            continue
        after = np.array([residual(q, op) for op in ops])
        if not np.isfinite(after).all() or np.any(after > np.maximum(before, 3) + 1e-8):
            continue
        if np.any(ease & (before <= 1) & (after > 1)):
            continue
        if (
            np.maximum(after[ease] - 1, 0).sum() + 1e-8
            < np.maximum(before[ease] - 1, 0).sum()
        ):
            return q
    return p
