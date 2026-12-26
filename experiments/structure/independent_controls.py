"""Matched sequential length projections with tied or independent Bézier controls."""

import numpy as np
from guard_cut_geometry import failures
from minimum_seam_radius import domain
from scipy.optimize import linprog
from shared_lengths import matrix, slopes
from solve_local_seam_graph import residual

from experiments.structure.turning_seams import LIMIT, TOL, anchored, weight
from sewable.solver import SolverConfig
from sewable.solver.solve import _degenerate_edges

EPS = 1e-5
FLOOR = 0.05


def layout(p):
    vertices = {}
    paths = {}
    n = 0
    for name, a in sorted(p.panels.items()):
        vertices[name] = slice(n, n + len(a.vertices))
        n += len(a.vertices)
        for j, (e, (s, t)) in enumerate(zip(a.edges, a.endpoints, strict=True)):
            mids = len(e.pts) - 2
            paths[name, j] = [
                vertices[name].start + s,
                *range(n, n + mids),
                vertices[name].start + t,
            ]
            n += mids
    return vertices, paths, n


def transform(p, motion, flex):
    vertices, paths, n = layout(p)
    u = np.asarray(motion, float)
    if (
        u.shape != (n, 2)
        or not np.isfinite(u).all()
        or abs(u).sum(axis=1).max() > LIMIT + EPS
    ):
        raise ValueError("Motion budget")
    q = p.copy()
    for name, v in vertices.items():
        panel = q.panels[name]
        panel.vertices += u[v]
        panel.sync_edges()
    for k, idx in paths.items():
        e = p.edge(k)
        f = q.edge(k)
        delta = u[idx]
        d = e.pts[-1] - e.pts[0]
        h = delta[-1] - delta[0]
        if anchored(e):
            if abs(delta - delta[0]).max() > EPS:
                raise ValueError("Unfrozen chord")
        else:
            if e.length() * (d @ h) / (d @ d) < domain(e)[0] - EPS:
                raise ValueError("Scale floor")
            if not flex:
                for a, w in zip(e.pts[1:-1], delta[1:-1], strict=True):
                    if abs(w - delta[0] - weight(d, a - e.pts[0]) @ h).max() > EPS:
                        raise ValueError("Control detachment")
        for j in range(1, len(idx) - 1):
            f.pts[j] = e.pts[j] + delta[j]
        if abs(np.array(f.pts) - np.array(e.pts) - delta).max() > EPS:
            raise ValueError("Endpoint mismatch")
        if len(idx) > 2:
            for a, b in zip(
                np.diff(e.pts, axis=0), np.diff(f.pts, axis=0), strict=True
            ):
                if a @ b < FLOOR * (a @ a) - EPS:
                    raise ValueError("Control reversal")
    return q


def step(p, ops, flex, current):
    _, paths, count = layout(p)
    n = 2 * count
    width = 2 * n + len(ops)
    ub = []
    rhs = []
    eq = []
    lengths = {}
    needed = {tuple(addr) for o in ops for addr in o[1:3]}

    def add(row, b):
        ub.append(row)
        rhs.append(b)

    def dot(i, a):
        return [
            (2 * i + j + off, x * sign)
            for j, x in enumerate(a)
            for off, sign in ((0, 1), (n, -1))
        ]

    for i in range(count):
        add([(2 * i + j + off, 1.0) for j in (0, 1) for off in (0, n)], LIMIT)
    for k, idx in paths.items():
        e = p.edge(k)
        s, t = idx[0], idx[-1]
        if anchored(e):
            for j in idx[1:]:
                for axis in np.eye(2):
                    eq.append(dot(s, axis) + dot(j, -axis))
            lengths[k] = e.length(), []
            continue
        d = e.pts[-1] - e.pts[0]
        grad = d * e.length() / (d @ d)
        add(dot(s, grad) + dot(t, -grad), -domain(e)[0])
        if len(idx) > 2:
            for j, vec in enumerate(np.diff(e.pts, axis=0)):
                add(dot(idx[j], vec) + dot(idx[j + 1], -vec), (1 - FLOOR) * (vec @ vec))
            if not flex:
                for j, v in zip(idx[1:-1], e.pts[1:-1], strict=True):
                    w = weight(d, v - e.pts[0])
                    for axis in np.eye(2):
                        eq.append(
                            dot(j, -axis) + dot(s, axis - axis @ w) + dot(t, axis @ w)
                        )
        if k in needed:
            # Linearize at the latest geometry; variables are absolute offsets from p.
            f = current.edge(k)
            terms = []
            offset = f.length()
            for j, g, x, y in zip(idx, f.length_grad(), e.pts, f.pts, strict=True):
                terms.extend(dot(j, g))
                offset += g @ (x - y)
            lengths[k] = offset, terms
    for j, op in enumerate(ops):
        a, x = lengths[tuple(op[1])]
        b, y = lengths[tuple(op[2])]
        lo, hi = slopes(op)
        for u, v in ((lo, -1.0), (-hi, 1.0)):
            add(
                [(h, w * u) for h, w in x]
                + [(h, w * v) for h, w in y]
                + [(2 * n + j, -1.0)],
                TOL - u * a - v * b,
            )
    spec = {
        "c": np.r_[np.ones(2 * n), np.full(len(ops), 1e5)],
        "A_ub": matrix(ub, width),
        "b_ub": rhs,
        "A_eq": matrix(eq, width) if eq else None,
        "b_eq": np.zeros(len(eq)) if eq else None,
    }
    ans = linprog(**spec, method="highs-ds")
    if not ans.success:
        ans = linprog(**spec, method="highs-ipm", options={"presolve": False})
    if not ans.success:
        raise ArithmeticError(ans.message)
    return (ans.x[:n] - ans.x[n : 2 * n]).reshape(-1, 2).tolist()


def admissible(p, q, allowed):
    if _degenerate_edges(q, SolverConfig().min_edge_mm, p):
        return "degenerate"
    if failures(q) - allowed:
        return "cut"
    return "accepted"


def candidate(p, ops, flex, allowed):
    q = p
    history = []
    status = "iterations"
    for _ in range(5):
        try:
            motion = step(p, ops, flex, q)
        except ArithmeticError:
            status = "unknown"
            break
        q = transform(p, motion, flex)
        err = max(residual(q, o) for o in ops)
        history.append({"motion": motion, "error": err})
        if err <= 3:
            status = admissible(p, q, allowed)
            break
        if (
            len(history) > 1
            and np.max(np.abs(np.array(history[-2]["motion"]) - motion)) < 1e-7
        ):
            status = "stationary"
            break
    return {"status": status, "steps": history}
