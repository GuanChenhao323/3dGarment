"""Outer bound on the best maximum directed seam error with fixed world controls.

Use one distribution over L1-ball corners per vertex and pairwise couplings
per edge. The same mean endpoint serves both incident edges. Jensen bounds
the length above by the coupled mean, while supporting planes bound it below.
Any true displacement admits this lift (e.g. independent corner draws).
"""

from itertools import product

import numpy as np
from scipy.optimize import linprog
from seam_reach import locked
from shared_lengths import matrix, slopes
from solve_local_seam_graph import residual, vertices

from sewable.core.geometry import CubicBezier, Line, QuadBezier


def worst(p, ops):
    return max((residual(p, op) for op in ops), default=0.0)


def model(p, ops, budget=10.0):
    if not np.isfinite(budget) or budget < 0:
        raise ValueError("Bad radius")
    pins = locked(p)
    bounds = [(0.0, worst(p, ops) + 1.0)]
    eq, ub = [], []
    masses, lengths = {}, {}
    corners = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], float) * budget

    def var(cap=1.0):
        bounds.append((0.0, cap))
        return len(bounds) - 1

    def distribution(key):
        if key not in masses:
            offsets = np.zeros((1, 2)) if key in pins or not budget else corners
            masses[key] = [(var(), u) for u in offsets]
            eq.append(([(i, 1) for i, _ in masses[key]], 1.0))
        return masses[key]

    def lift(ref):
        if ref in lengths:
            return lengths[ref]
        edge = p.edge(ref)
        a, b = [distribution(k) for k in vertices(p, ref)]
        if len(a) == len(b) == 1:
            val = edge.length()
            lengths[ref] = var(val)
            bounds[-1] = (val, val)
            return lengths[ref]
        if not isinstance(edge, (Line, QuadBezier, CubicBezier)):
            raise TypeError("Unpinned arc")
        samples = []
        cp = edge.copy()
        pairs = {}
        for (i, x), (j, y) in product(a, b):
            cp.pts[0] = edge.pts[0] + x
            cp.pts[-1] = edge.pts[-1] + y
            pairs[i, j] = var()
            samples.append((pairs[i, j], cp.length(), cp.length_grad(), x, y))
        for i, _ in a:
            eq.append(([(i, -1)] + [(pairs[i, j], 1) for j, _ in b], 0.0))
        for j, _ in b:
            eq.append(([(j, -1)] + [(pairs[i, j], 1) for i, _ in a], 0.0))
        h = lengths[ref] = var(max(s[1] for s in samples) + 1.0)
        ub.append(([(h, 1)] + [(k, -v) for k, v, *_ in samples], 0.0))
        zero = np.zeros(2)
        samples.append((None, edge.length(), edge.length_grad(), zero, zero))
        for _, v, g, x, y in samples:
            row = [(h, -1)]
            row.extend((i, g[0] @ d) for i, d in a)
            row.extend((j, g[-1] @ d) for j, d in b)
            ub.append((row, g[0] @ x + g[-1] @ y - v))
        return h

    for op in ops:
        lo, hi = slopes(op)
        a, b = [lift(tuple(r)) for r in op[1:3]]
        ub.extend(
            [([(a, lo), (b, -1), (0, -1)], 0.0), ([(a, -hi), (b, 1), (0, -1)], 0.0)]
        )

    n = len(bounds)

    def rows(items):
        return matrix([r for r, _ in items], n), np.array([b for _, b in items])

    return (*rows(ub), *rows(eq), np.asarray(bounds), masses)


def lower(problem, proof):
    """Re-evaluate a Lagrangian lower bound. No assumption of dual optimality."""
    A, b, E, f, box, _ = problem
    fp = np.longdouble
    cost = np.zeros(len(box), dtype=fp)
    cost[0] = 1
    constant = fp(0)
    for name, M, rhs in (("le", A, b), ("eq", E, f)):
        dual = np.zeros(len(rhs), dtype=fp)
        for j, d in proof[name]:
            if not (0 <= j < len(rhs) and np.isfinite(d)) or (name == "le" and d > 0):
                raise ValueError("Bad multiplier")
            dual[j] = d
        constant += dual @ rhs.astype(fp)
        coo = M.tocoo()
        np.add.at(cost, coo.col, -coo.data * dual[coo.row])
    value = constant + np.min(cost[:, None] * box, axis=1).sum()
    if not np.isfinite(value):
        raise ValueError("Nonfinite bound")
    return float(value)


def diagnose(p, ops, budget=10.0):
    initial = worst(p, ops)
    if initial <= 3:
        return {"status": "initial", "error": initial}
    problem = model(p, ops, budget)
    A, b, E, f, box, masses = problem
    cost = np.zeros(len(box))
    cost[0] = 1
    sol = linprog(cost, A, b, E, f, bounds=box, method="highs-ds")
    if not sol.success:
        return {"status": "unknown", "solver_status": int(sol.status)}
    proof = {
        name: [[i, float(v)] for i, v in enumerate(vals) if v]
        for name, vals in (
            ("le", np.minimum(0, sol.ineqlin.marginals)),
            ("eq", sol.eqlin.marginals),
        )
    }
    lb = lower(problem, proof)
    if lb > initial + 1e-5:
        raise ValueError("Lower bound exceeds original error")
    if lb > 3.00001:
        return {"status": "joint", "bound": lb, "dual": proof}
    q = p.copy()
    moves = []
    for (name, i), mass in masses.items():
        u = sum(sol.x[j] * x for j, x in mass)
        r = np.abs(u).sum()
        if r > budget:
            u *= budget / r
        if r:
            q.panels[name].vertices[i] += u
            moves.append([name, int(i), u.tolist()])
    for panel in q.panels.values():
        panel.sync_edges()
    error = worst(q, ops)
    if error <= 3:
        return {"status": "witness", "error": error, "moves": moves}
    return {"status": "unknown", "bound": lb, "trial": error}
