"""Relinearize a local seam system without refilling any vertex's path budget."""

from itertools import product

import numpy as np
from scipy.optimize import linprog
from solve_local_seam_graph import residual, vertices

from sewable.core.geometry import Arc
from sewable.solver import SolverConfig
from sewable.solver.solve import _degenerate_edges


def frozen(p):
    return {
        key
        for k, v in p.panels.items()
        for i, e in enumerate(v.edges)
        if isinstance(e, Arc)
        for key in vertices(p, (k, i))
    }


def interval(p, ref, fixed):
    """Outward bounds for the engine's quadrature length with fixed controls.

    Positive-weight sums of norms of affine derivatives are convex. The tangent
    gives a lower bound, and a maximum occurs at a product of L1 vertices.
    Independent endpoint perturbations relax any shared-vertex restrictions.
    """
    edge = p.edge(tuple(ref))
    if isinstance(edge, Arc):
        return edge.length(), edge.length()
    keys = vertices(p, ref)
    grads = edge.length_grad()
    lower = edge.length()
    options = []
    diamond = 10 * np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])
    for key, i in zip(keys, (0, -1), strict=True):
        if key in fixed:
            options.append([edge.pts[i]])
        else:
            options.append(edge.pts[i] + diamond)
            lower -= 10 * np.max(abs(grads[i]))
    upper = max(
        type(edge)(a, *edge.pts[1:-1], b).length() for a, b in product(*options)
    )
    return float(max(0, lower)), float(upper)


def minimum_gap(p, op):
    if op[0] != "gather" or op[3] <= 0:
        raise ValueError("Expected a positive ratio equality")
    fixed = frozen(p)
    (lo, hi), (l2, h2) = [interval(p, r, fixed) for r in op[1:3]]
    return max(0.0, lo / op[3] - h2, l2 - hi / op[3])


def direction(p, ops, spent, fixed, ring):
    groups = [{key for r in op[1:3] for key in vertices(p, r)} - fixed for op in ops]
    active = set().union(
        *(g for g, o in zip(groups, ops, strict=True) if residual(p, o) > 3)
    )
    if ring:
        active = active.union(*(g for g in groups if g & active))
    index = {
        key: 2 * i
        for i, key in enumerate(
            sorted(k for k in active if spent.get(k, 0) < 10 - 1e-7)
        )
    }
    if not index:
        return {}
    n = 2 * len(index)
    size = 2 * n + len(ops)
    rows = []
    rhs = []
    for key, i in index.items():
        row = np.zeros(size)
        row[i : i + 2] = row[n + i : n + i + 2] = 1
        rows.append(row)
        rhs.append(10 - spent.get(key, 0))
    for j, op in enumerate(ops):
        a, b = map(tuple, op[1:3])
        plus = (
            1 / op[3]
            if op[0] == "gather"
            else 1 / (1 + op[3])
            if op[0] == "ease"
            else 1
        )
        minus = plus if op[0] == "gather" else 1
        for ca, cb in ((plus, -1), (-minus, 1)):
            row = np.zeros(size)
            limit = 2.99
            for ref, w in ((a, ca), (b, cb)):
                edge = p.edge(ref)
                limit -= w * edge.length()
                gs = edge.length_grad()
                for key, g in zip(vertices(p, ref), (gs[0], gs[-1]), strict=True):
                    if key in index:
                        i = index[key]
                        row[i : i + 2] += w * g
            row[n : 2 * n] = -row[:n]
            row[2 * n + j] = -1
            rows.append(row)
            rhs.append(limit)
    opt = linprog(
        np.r_[np.full(2 * n, 0.02), np.ones(len(ops))],
        A_ub=rows,
        b_ub=rhs,
        method="highs-ds",
    )
    if not opt.success:
        raise RuntimeError(opt.message)
    dx = opt.x[:n] - opt.x[n : 2 * n]
    return {
        k: dx[i : i + 2]
        for k, i in index.items()
        if np.linalg.norm(dx[i : i + 2]) > 1e-8
    }


def refine(parent, ops, *, ring=False):
    p = parent
    spent = {}
    fixed = frozen(p)
    trace = []
    for _ in range(6):
        before = np.array([residual(p, op) for op in ops])
        if not np.any(before > 3):
            break
        step = direction(p, ops, spent, fixed, ring)
        if not step:
            break
        for scale in (1.0, 0.5, 0.25, 0.125):
            q = p.copy()
            for (name, i), dx in step.items():
                q.panels[name].vertices[i] += scale * dx
            for name in {k[0] for k in step}:
                q.panels[name].sync_edges()
            if _degenerate_edges(q, SolverConfig().min_edge_mm, parent):
                continue
            after = np.array([residual(q, op) for op in ops])
            if np.any((before <= 3) & (after > 3)):
                continue
            if np.maximum(after - 2.99, 0).sum() >= np.maximum(before - 2.99, 0).sum():
                continue
            for key, dx in step.items():
                spent[key] = spent.get(key, 0) + float(scale * abs(dx).sum())
            if max(spent.values()) > 10.00001:
                raise ValueError("Path budget exceeded")
            p = q
            trace.append(
                {
                    "scale": scale,
                    "max_path": max(spent.values()),
                    "residuals": after.tolist(),
                }
            )
            break
        else:
            break
    return p, trace
