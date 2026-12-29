"""Convex outer approximation with shared endpoints and mobile interior controls."""

import json
from itertools import product

import numpy as np
from scipy.optimize import linprog
from shared_endpoint_bound import lower, worst
from shared_lengths import matrix, slopes

from experiments.structure.independent_controls import layout
from sewable.core.geometry import GL_T, GL_W, Arc, CubicBezier, Line, QuadBezier

CORNERS = 10 * np.array([[1.0, 0], [-1, 0], [0, 1], [0, -1]])
LIMIT = 3.00001


def samples(edge):
    pts = np.asarray(edge.pts)
    grid = np.array(list(product(range(4), repeat=len(pts))))
    pos = pts + CORNERS[grid]
    if isinstance(edge, Line):
        values = np.linalg.norm(pos[:, 1] - pos[:, 0], axis=1)
    elif isinstance(edge, (QuadBezier, CubicBezier)):
        values = np.linalg.norm(edge.dbasis(GL_T).T @ pos, axis=2) @ GL_W
    else:
        raise TypeError("Unexpected curve")
    return grid, values


def support(edge, delta):
    # Homogeneity avoids relying on exact differentiability at zero speed.
    pts = np.asarray(edge.pts)
    grad = np.asarray(type(edge)(*(pts + delta)).length_grad())
    return float(np.sum(pts * grad)), grad @ CORNERS.T


def interval(edge):
    if isinstance(edge, Arc):
        return edge.length(), edge.length()
    b, g = support(edge, 0.0)
    return max(0.0, b + g.min(axis=1).sum()), float(samples(edge)[1].max())


def isolated(p, ops):
    ranges = {
        r: interval(p.edge(r))
        for r in sorted({tuple(r) for op in ops for r in op[1:3]})
    }
    out = []
    for op in ops:
        lo, hi = slopes(op)
        (a, b), (c, d) = [ranges[tuple(r)] for r in op[1:3]]
        out.append(float(max(0.0, lo * a - d, c - hi * b)))
    return out


def relaxation(p, ops, centers):
    _, paths, _ = layout(p)
    box = [(0.0, worst(p, ops) + 1.0)]
    eq, ub = [], []
    mass = {}
    length = {}

    def var(cap=1.0):
        box.append((0.0, cap))
        return len(box) - 1

    for ref in sorted({tuple(r) for op in ops for r in op[1:3]}):
        e = p.edge(ref)
        if isinstance(e, Arc):
            length[ref] = var(e.length())
            box[-1] = (e.length(), e.length())
            continue
        ids = paths[ref]
        grid, values = samples(e)
        joints = [var() for _ in values]
        h = length[ref] = var(float(values.max()) + 1.0)
        ub.append(([(h, 1.0)] + list(zip(joints, -values, strict=True)), 0.0))
        for a, i in enumerate(ids):
            if i not in mass:
                mass[i] = [var() for _ in CORNERS]
                eq.append(([(j, 1.0) for j in mass[i]], 1.0))
            for k, j in enumerate(mass[i]):
                eq.append(
                    (
                        [(j, -1.0)]
                        + [(joints[m], 1.0) for m in np.flatnonzero(grid[:, a] == k)],
                        0.0,
                    )
                )
        for u in [0.0, *(np.asarray(c)[ids] for c in centers)]:
            b, g = support(e, u)
            ub.append(
                (
                    [(h, -1.0)]
                    + [
                        (j, v)
                        for i, grad in zip(ids, g, strict=True)
                        for j, v in zip(mass[i], grad, strict=True)
                    ],
                    -b,
                )
            )
    for op in ops:
        x, y = [length[tuple(r)] for r in op[1:3]]
        lo, hi = slopes(op)
        for a, b in [(lo, -1.0), (-hi, 1.0)]:
            ub.append(([(x, a), (y, b), (0, -1.0)], 0.0))

    def rows(seq):
        return matrix([r for r, _ in seq], len(box)), np.array([v for _, v in seq])

    return (*rows(ub), *rows(eq), np.asarray(box), mass)


def replay(p, ops, proof):
    val = lower(relaxation(p, ops, proof["centers"]), proof["dual"])
    if val > worst(p, ops) + 1e-5 or abs(val - proof["bound"]) > 1e-7:
        raise ValueError("Inconsistent lower bound")
    return val


def diagnose(p, ops):
    if not ops:
        raise ValueError("Empty request set")
    ind = isolated(p, ops)
    centers = []
    best = None
    for _ in range(4):
        prob = relaxation(p, ops, centers)
        a, b, e, f, box, mass = prob
        cost = np.zeros(len(box))
        cost[0] = 1.0
        sol = linprog(cost, a, b, e, f, bounds=box, method="highs-ds")
        if not sol.success:
            break
        dual = {
            k: [[i, float(v)] for i, v in enumerate(seq) if v]
            for k, seq in (
                ("le", np.minimum(sol.ineqlin.marginals, 0)),
                ("eq", sol.eqlin.marginals),
            )
        }
        val = lower(prob, dual)
        if best is None or val > best["bound"]:
            best = {"bound": val, "dual": dual, "centers": centers.copy()}
        if val > LIMIT:
            break
        u = np.zeros((layout(p)[2], 2))
        for i, cols in mass.items():
            u[i] = sol.x[cols] @ CORNERS
        centers.append(u.tolist())
    if best is None:
        return {"state": "unknown", "isolated": ind}
    check = replay(p, ops, json.loads(json.dumps(best)))
    state = ("isolated" if max(ind) > LIMIT else "coupled") if check > LIMIT else "open"
    return {**best, "state": state, "isolated": ind}
