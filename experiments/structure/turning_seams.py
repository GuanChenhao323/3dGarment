"""Bound a whole rotated curve via endpoint-affine control point motion."""

import numpy as np
from free_boundary_lengths import free_edges
from guard_cut_geometry import failures
from minimum_seam_radius import domain
from scipy.optimize import linprog
from shared_lengths import DIAGONALS, matrix, slopes
from solve_local_seam_graph import residual

from sewable.core.geometry import Arc
from sewable.solver import SolverConfig
from sewable.solver.solve import _degenerate_edges

LIMIT = 10.0
TOL = 2.98


def weight(d, v):
    # Complex multiplier v/d in real coordinates.
    x, y = d
    u, w = v
    return np.array(
        [[x * u + y * w, y * u - x * w], [x * w - y * u, x * u + y * w]]
    ) / (x * x + y * y)


def anchored(e):
    return isinstance(e, Arc) or e.chord() < 1e-7 or e.length() < 1e-7


def transform(p, move):
    q = p.copy()
    if set(move) != set(p.panels):
        raise ValueError("Missing vertices")
    for name, panel in q.panels.items():
        prev = p.panels[name]
        u = np.array(move[name], dtype=float)
        if (
            u.shape != prev.vertices.shape
            or not np.isfinite(u).all()
            or abs(u).sum(1).max() > LIMIT + 1e-5
        ):
            raise ValueError("Invalid vertex motion")
        panel.vertices += u
        panel.sync_edges()
        for e, f, (i, j) in zip(prev.edges, panel.edges, prev.endpoints, strict=True):
            d = e.pts[-1] - e.pts[0]
            h = u[j] - u[i]
            if anchored(e):
                if np.linalg.norm(h) > 1e-6:
                    raise ValueError("Changed frozen chord")
            elif e.length() * ((d @ h) / (d @ d)) < domain(e)[0] - 1e-5:
                raise ValueError("Invalid edge scale")
            for k, v in enumerate(e.pts[1:-1], 1):
                delta = u[i] if anchored(e) else u[i] + weight(d, v - e.pts[0]) @ h
                if abs(delta).sum() > LIMIT + 1e-5:
                    raise ValueError("Invalid control motion")
                f.pts[k] = v + delta
    return q


def propose(p, ops, turn, at):
    lookup = {
        (name, i): None
        for name, a in sorted(p.panels.items())
        for i in range(len(a.vertices))
    }
    lookup = {k: 2 * j for j, k in enumerate(lookup)}
    n = 2 * len(lookup)
    free = free_edges(p)
    eq = []
    rows = []
    rhs = []
    lengths = {}

    def push(entries, b):
        rows.append(entries)
        rhs.append(b)

    def shift(i, v):
        return [
            (i + offset + k, sign * x)
            for k, x in enumerate(v)
            for offset, sign in ((0, 1), (n, -1))
        ]

    for i in lookup.values():
        push([(i + k, 1.0) for k in (0, 1, n, n + 1)], LIMIT)
    for name, panel in sorted(p.panels.items()):
        for t, (e, (a, b)) in enumerate(zip(panel.edges, panel.endpoints, strict=True)):
            key = (name, t)
            i, j = lookup[name, a], lookup[name, b]
            d = e.pts[-1] - e.pts[0]
            if anchored(e):
                for v in np.eye(2):
                    eq.append(shift(i, v) + shift(j, -v))
                lengths[key] = (e.length(), [])
                continue
            unit = d / np.linalg.norm(d)
            rate = e.length() / np.linalg.norm(d)
            push(shift(i, unit * rate) + shift(j, -unit * rate), -domain(e)[0])
            if not turn and key not in free:
                normal = np.array([-unit[1], unit[0]])
                eq.append(shift(i, normal) + shift(j, -normal))
            for v in e.pts[1:-1]:
                w = weight(d, v - e.pts[0])
                for r in np.vstack([DIAGONALS, -DIAGONALS]):
                    push(shift(i, r - r @ w) + shift(j, r @ w), LIMIT)
            if key not in free:
                f = at.edge(key)
                chord = f.pts[-1] - f.pts[0]
                grad = rate * chord / np.linalg.norm(chord)
                lengths[key] = (grad @ d, shift(i, -grad) + shift(j, grad))
    for op in ops:
        a, va = lengths[tuple(op[1])]
        b, vb = lengths[tuple(op[2])]
        low, high = slopes(op)
        for u, v in ((low, -1.0), (-high, 1.0)):
            push(
                [(k, u * x) for k, x in va] + [(k, v * x) for k, x in vb],
                TOL - u * a - v * b,
            )
    lp = {
        "c": np.ones(2 * n),
        "A_ub": matrix(rows, 2 * n),
        "b_ub": np.array(rhs),
        "A_eq": matrix(eq, 2 * n) if eq else None,
        "b_eq": np.zeros(len(eq)) if eq else None,
    }
    sol = linprog(**lp, method="highs-ds")
    if not sol.success and sol.status != 2:
        sol = linprog(**lp, method="highs-ipm", options={"presolve": False})
    if sol.status == 2:
        return None
    if not sol.success:
        raise ArithmeticError(sol.message)
    motion = sol.x[:n] - sol.x[n:]
    return {
        name: [
            motion[lookup[name, i] : lookup[name, i] + 2].tolist()
            for i in range(len(a.vertices))
        ]
        for name, a in p.panels.items()
    }


def candidate(p, ops, turn):
    q = p
    history = []
    status = "iterations"
    for _ in range(5):
        try:
            step = propose(p, ops, turn, q)
        except ArithmeticError:
            status = "unknown"
            break
        if step is None:
            status = "linear"
            break
        q = transform(p, step)
        err = max(residual(q, o) for o in ops)
        history.append({"motion": step, "error": err})
        if err <= 3.0:
            if _degenerate_edges(q, SolverConfig().min_edge_mm, p):
                status = "degenerate"
            elif failures(q) - failures(p):
                status = "cut"
            else:
                status = "accepted"
            break
    return {"status": status, "steps": history}
