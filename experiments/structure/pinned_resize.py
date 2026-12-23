"""Propagate fixed panel changes through shared endpoint and seam constraints."""

import numpy as np
from compare_visible_repairs import pair
from scipy.optimize import linprog
from screen_panel_edits import keys, lengths, ratios
from solve_local_seam_graph import residual, vertices

from sewable.core.geometry import Arc
from sewable.solver import SolverConfig
from sewable.solver.solve import _degenerate_edges

MODES = (
    "ratio",
    "loose",
    "equal",
    "emitted",
    "lookup",
    "release",
    "retrieved",
    "reverse",
)


def programs(p, emitted, lookup):
    graph = sorted(pair(s.a, s.b) for s in p.stitches)
    if not graph or any(keys(cmd) != graph for cmd in (emitted, lookup)):
        raise ValueError("Invalid addresses")
    measured = ratios(graph, lengths(p, {v for k in graph for v in k}))
    out = {k: [] for k in MODES}
    for m, e, t in zip(measured, emitted, lookup, strict=True):
        if not pair(*m[1:3]) == pair(*e[1:3]) == pair(*t[1:3]):
            raise ValueError("Address order")

        def usable(op, m=m):
            return (op, 3.0) if op and residual(p, op) <= 3 else (m, 0.01)

        out["ratio"].append((m, 0.01))
        out["loose"].append((m, 3.0))
        out["equal"].append(usable(["seam_equal", *pair(*m[1:3])]))
        out["emitted"].append(usable(e))
        out["lookup"].append(usable(t))
        out["release"].append(usable(e if e[0] == "ease" else None))
        out["retrieved"].append(usable(t if t[0] == "ease" else None))
        out["reverse"].append(
            usable(["ease", e[2], e[1], e[3]] if e[0] == "ease" else None)
        )
    return out


def excess(p, ops):
    return np.asarray([max(0.0, residual(p, op) - tol) for op, tol in ops])


def movable(p, pin, ops):
    arcs = {
        v
        for name, panel in p.panels.items()
        for j, edge in enumerate(panel.edges)
        if isinstance(edge, Arc)
        for v in vertices(p, (name, j))
    }
    return sorted(
        {v for op, _ in ops for a in op[1:3] if a[0] != pin for v in vertices(p, a)}
        - arcs
    )


def branches(op):
    pos = (
        1 / op[3] if op[0] == "gather" else 1 / (1 + op[3]) if op[0] == "ease" else 1.0
    )
    neg = pos if op[0] == "gather" else 1.0
    return ((pos, -1.0), (-neg, 1.0))


def step(parent, p, ops, active):
    # Variables are signed total offsets from the parent, represented by two nonnegative parts.
    idx = {k: 2 * i for i, k in enumerate(active)}
    d = np.concatenate(
        [p.panels[k].vertices[j] - parent.panels[k].vertices[j] for k, j in active]
    )
    n = len(d)
    a = np.zeros((len(active) + 2 * len(ops), 2 * n + len(ops)))
    b = np.full(len(a), 10.0)
    for l in idx.values():
        a[l // 2, l : l + 2] = a[l // 2, n + l : n + l + 2] = 1.0
    for j, (op, tol) in enumerate(ops):
        for z, weights in enumerate(branches(op)):
            i = len(idx) + 2 * j + z
            b[i] = tol - min(0.01, tol / 10)
            for ref, c in zip(op[1:3], weights, strict=True):
                edge = p.edge(tuple(ref))
                b[i] -= c * edge.length()
                grads = edge.length_grad()
                for k, g in zip(vertices(p, ref), (grads[0], grads[-1]), strict=True):
                    if k in idx:
                        l = idx[k]
                        a[i, l : l + 2] += c * g
            b[i] += a[i, :n] @ d
            a[i, n : 2 * n] = -a[i, :n]
            a[i, 2 * n + j] = -1.0
    result = linprog(
        np.r_[np.full(2 * n, 0.02), np.ones(len(ops))],
        A_ub=a,
        b_ub=b,
        method="highs-ds",
    )
    if not result.success:
        raise RuntimeError(result.message)
    return (result.x[:n] - result.x[n : 2 * n] - d).reshape(-1, 2)


def propagate(parent, edited, pin, ops):
    p = edited
    before = excess(p, ops)
    active = movable(p, pin, ops)
    if not active:
        return p
    for _ in range(3):
        if not before.any():
            break
        motion = step(parent, p, ops, active)
        for scale in (1.0, 0.5, 0.25, 0.125):
            q = p.copy()
            for (name, j), v in zip(active, motion, strict=True):
                q.panels[name].vertices[j] += scale * v
            for name in sorted({k[0] for k in active}):
                q.panels[name].sync_edges()
            if _degenerate_edges(q, SolverConfig().min_edge_mm, p):
                continue
            after = excess(q, ops)
            if after.sum() + 1e-9 < before.sum() and not np.any(
                (before == 0) & (after > 0)
            ):
                p, before = q, after
                break
        else:
            break
    return p
