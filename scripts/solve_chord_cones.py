"""Bound endpoint similarities, then seek a common solution with conservative length inequalities."""

from itertools import product

import numpy as np
from bound_free_seams import floor_gap
from close_program_balance import transform
from scipy.optimize import linprog
from solve_local_seam_graph import residual

CAPS = (10, 20, 40, 80)


def radii(vector, cap):
    """Extrema of the norm on vector + B1(2*cap), by projection and corners."""
    if cap < 0:
        raise ValueError("Negative movement")
    a, b = sorted(map(abs, vector), reverse=True)
    r = 2 * cap
    low = np.hypot(a - r, b) if r <= a - b else max(0.0, a + b - r) / np.sqrt(2.0)
    return float(low), float(np.hypot(a + r, b))


def scaffold(pattern):
    ids = {}
    edges = {}
    for k, panel in pattern.panels.items():
        for i in range(len(panel.vertices)):
            ids[k, i] = len(ids)
        for j, ((s, t), e) in enumerate(zip(panel.endpoints, panel.edges, strict=True)):
            v = panel.vertices[t] - panel.vertices[s]
            length = np.linalg.norm(v)
            if length < 1e-9:
                raise ValueError("Zero chord")
            edges[k, j] = (ids[k, s], ids[k, t], v, e.length() / length, v / length)
    return ids, edges


def intervals(edges, ops, cap):
    blocked = []
    for j, op in enumerate(ops):
        pair = []
        for key in op[1:3]:
            _, _, v, k, _ = edges[tuple(key)]
            pair.append([k * x for x in radii(v, cap)])
        left, right = pair
        lower = floor_gap(op, left, right)
        if lower > 3.00001:
            factor = (
                1 / op[3]
                if op[0] == "gather"
                else 1 / (1 + op[3])
                if op[0] == "ease"
                else 1
            )
            side = "receiver" if left[0] * factor > right[1] + 3 else "donor"
            blocked.append(
                {
                    "index": j,
                    "kind": op[0],
                    "lower": float(lower),
                    "short": side,
                    "ranges": np.asarray(pair).tolist(),
                }
            )
    return blocked


def inequalities(ops):
    for op in ops:
        a, b = map(tuple, op[1:3])
        if op[0] == "gather":
            scale = reverse = 1 / op[3]
        elif op[0] == "ease":
            scale, reverse = 1 / (1 + op[3]), 1.0
        elif op[0] == "seam_equal":
            scale = reverse = 1.0
        else:
            raise ValueError("Unknown relation")
        yield a, scale, b, 1.0
        yield b, 1.0, a, reverse


def coordinates(edges, ops, n, cap):
    # Each vertex owns one vector and a bound on its L1 norm. The last
    # variable bounds every such norm and is the primary objective.
    size = 3 * n + 1
    A = []
    b = []

    def add(limit):
        row = np.zeros(size)
        A.append(row)
        b.append(limit)
        return row

    for i in range(n):
        for sign in product((-1, 1), repeat=2):
            row = add(0.0)
            row[2 * i : 2 * i + 2] = sign
            row[2 * n + i] = -1.0
        row = add(0.0)
        row[2 * n + i] = 1.0
        row[-1] = -1.0

    def insert(row, ref, w):
        s, t, v, _, _ = edges[ref]
        row[2 * s : 2 * s + 2] -= w
        row[2 * t : 2 * t + 2] += w
        return float(w @ v)

    for ref, (_, _, v, _, u) in edges.items():
        row = add(-min(0.1, np.linalg.norm(v)))
        b[-1] -= insert(row, ref, -u)
    cons = list(inequalities(ops))

    def plane(lhs, k, rhs, h, u):
        row = add(2.99)
        b[-1] -= insert(row, lhs, u * k * edges[lhs][3])
        b[-1] -= insert(row, rhs, -edges[rhs][4] * h * edges[rhs][3])

    for a, k, c, h in cons:
        plane(a, k, c, h, edges[a][4])
    path = []
    for _ in range(32):
        sol = linprog(
            np.r_[np.zeros(2 * n), np.full(n, 0.01 / n), 1.0],
            A_ub=A,
            b_ub=b,
            bounds=[(None, None)] * (2 * n) + [(0, None)] * n + [(0, cap)],
            method="highs-ds",
            options={"primal_feasibility_tolerance": 1e-8},
        )
        if not sol.success:
            return None, "restricted" if sol.status == 2 else "numeric", path
        delta = sol.x[: 2 * n].reshape(n, 2)
        vec = {ref: v + delta[t] - delta[s] for ref, (s, t, v, _, _) in edges.items()}
        start = len(b)
        worst = 0.0
        for a, k, c, h in cons:
            norm = np.linalg.norm(vec[a])
            gap = k * edges[a][3] * norm - h * edges[c][3] * (vec[c] @ edges[c][4])
            worst = max(worst, gap)
            if gap > 2.990001:
                plane(a, k, c, h, vec[a] / norm)
        path.append([float(sol.fun), float(worst), len(b) - start])
        if len(b) == start:
            return delta, "ok", path
    return None, "iterations", path


def solve(pattern, ops, cap=80):
    ids, edges = scaffold(pattern)
    if all(residual(pattern, x) <= 3 for x in ops):
        return pattern, "raw", 0.0, []
    delta, status, path = coordinates(edges, ops, len(ids), cap)
    if delta is None:
        return None, status, None, path
    peak = float(np.abs(delta).sum(axis=1).max())
    if peak > cap + 1e-5:
        raise ValueError("Movement cap")
    q = pattern.copy()
    for k, v in q.panels.items():
        transform(
            v, v.vertices + np.array([delta[ids[k, i]] for i in range(len(v.vertices))])
        )
    for ref, (s, t, v, k, _) in edges.items():
        predicted = k * np.linalg.norm(v + delta[t] - delta[s])
        if abs(q.edge(ref).length() - predicted) > 1e-5:
            raise ValueError("Curve similarity mismatch")
    if any(residual(q, x) > 3 for x in ops):
        raise ValueError("Bad certificate")
    return q, status, peak, path
