"""Matched linearly constrained motion with optional independent Bézier controls."""

import numpy as np
from guard_cut_geometry import failures
from scipy.optimize import linprog
from shared_lengths import matrix, slopes
from solve_local_seam_graph import residual

from experiments.structure import turning_seams as turn
from sewable.solver import SolverConfig
from sewable.solver.solve import _degenerate_edges


def indices(p):
    vertices = {}
    controls = {}
    for name, panel in sorted(p.panels.items()):
        for j in range(len(panel.vertices)):
            vertices[name, j] = len(vertices)
    for name, panel in sorted(p.panels.items()):
        for j, e in enumerate(panel.edges):
            for k in range(1, len(e.pts) - 1):
                controls[name, j, k] = len(vertices) + len(controls)
    return vertices, controls


def apply(p, motion):
    v, c = indices(p)
    m = np.asarray(motion, dtype=float)
    if (
        m.shape != (len(v) + len(c), 2)
        or not np.isfinite(m).all()
        or abs(m).sum(1).max() > turn.LIMIT + 1e-5
    ):
        raise ValueError("Invalid control motion")
    q = p.copy()
    for (name, j), i in v.items():
        q.panels[name].vertices[j] += m[i]
    for panel in q.panels.values():
        panel.sync_edges()
    for (name, j, k), i in c.items():
        q.edge((name, j)).pts[k] += m[i]
    for name, panel in p.panels.items():
        for j, edge in enumerate(panel.edges):
            e = q.edge((name, j))
            d = edge.pts[-1] - edge.pts[0]
            change = e.pts[-1] - e.pts[0] - d
            if turn.anchored(edge):
                if np.linalg.norm(change) > 1e-5:
                    raise ValueError("Frozen edge changed")
            elif edge.length() * (d @ change) / (d @ d) < turn.domain(edge)[0] - 1e-5:
                raise ValueError("Excessive chord contraction")
    return q


def propose(p, ops, flex, at):
    vertices, controls = indices(p)
    n = 2 * (len(vertices) + len(controls))
    rows = []
    rhs = []
    eq = []
    lengths = {}

    def shift(i, g):
        return [
            (2 * i + k + o, s * t)
            for k, t in enumerate(g)
            for o, s in ((0, 1), (n, -1))
        ]

    def push(r, b):
        rows.append(r)
        rhs.append(b)

    for i in range(0, n, 2):
        push([(i + d, 1.0) for d in (0, 1, n, n + 1)], turn.LIMIT)
    used = {tuple(x) for op in ops for x in op[1:3]}
    for name, panel in sorted(p.panels.items()):
        for t, (edge, (a, b)) in enumerate(
            zip(panel.edges, panel.endpoints, strict=True)
        ):
            key = (name, t)
            i, j = vertices[name, a], vertices[name, b]
            ids = [i, *[controls[name, t, k] for k in range(1, len(edge.pts) - 1)], j]
            if turn.anchored(edge):
                for z in ids[1:]:
                    for g in np.eye(2):
                        eq.append(shift(z, g) + shift(i, -g))
                lengths[key] = (edge.length(), [])
                continue
            d = edge.pts[-1] - edge.pts[0]
            grad = d * edge.length() / (d @ d)
            push(shift(i, grad) + shift(j, -grad), -turn.domain(edge)[0])
            if not flex:
                for z, pt in zip(ids[1:-1], edge.pts[1:-1], strict=True):
                    w = turn.weight(d, pt - edge.pts[0])
                    for g in np.eye(2):
                        eq.append(shift(z, g) + shift(i, g @ w - g) + shift(j, -g @ w))
            if key not in used:
                continue
            e = at.edge(key)
            const = e.length()
            coeff = []
            for idx, g, old, now in zip(
                ids, e.length_grad(), edge.pts, e.pts, strict=True
            ):
                const += g @ (old - now)
                coeff.extend(shift(idx, g))
            lengths[key] = (const, coeff)
    for op in ops:
        a, va = lengths[tuple(op[1])]
        b, vb = lengths[tuple(op[2])]
        low, high = slopes(op)
        for x, y in ((low, -1.0), (-high, 1.0)):
            push(
                [(j, x * z) for j, z in va] + [(j, y * z) for j, z in vb],
                turn.TOL - x * a - y * b,
            )
    params = {
        "c": np.ones(2 * n),
        "A_ub": matrix(rows, 2 * n),
        "b_ub": np.array(rhs),
        "A_eq": matrix(eq, 2 * n) if eq else None,
        "b_eq": np.zeros(len(eq)) if eq else None,
    }
    result = linprog(**params, method="highs-ds")
    if not result.success and result.status != 2:
        result = linprog(**params, method="highs-ipm", options={"presolve": False})
    if result.status == 2:
        return None
    if not result.success:
        raise ArithmeticError(result.message)
    return (result.x[:n] - result.x[n:]).reshape(-1, 2).tolist()


def valid(q, p, allowed, ops):
    if max(residual(q, op) for op in ops) > 3:
        return "iterations"
    if _degenerate_edges(q, SolverConfig().min_edge_mm, p):
        return "degenerate"
    if failures(q) - allowed:
        return "cut"
    return "accepted"


def attempt(p, ops, flex, allowed):
    q = p
    status = "iterations"
    steps = []
    for _ in range(5):
        try:
            motion = propose(p, ops, flex, q)
        except ArithmeticError:
            status = "unknown"
            break
        if motion is None:
            status = "linear"
            break
        q = apply(p, motion)
        status = valid(q, p, allowed, ops)
        steps.append({"motion": motion, "error": max(residual(q, op) for op in ops)})
        if status == "accepted":
            break
    return {"status": status, "steps": steps}
