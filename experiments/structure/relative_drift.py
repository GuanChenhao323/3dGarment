"""Paired linear programs for vertex motion versus relative edge-vector change."""

import numpy as np
from free_boundary_lengths import free_edges, restore
from minimum_seam_radius import domain
from scipy.optimize import linprog
from shared_lengths import DIAGONALS, TARGET, matrix, slopes, support
from solve_local_seam_graph import residual

from experiments.structure.independent_controls import admissible
from sewable.core.geometry import Line

CAP = 30.0
METHODS = ("move", "relative")


def form(p, ops):
    free = free_edges(p)
    vertices = {}
    edges = {}
    for name, panel in sorted(p.panels.items()):
        if not panel.is_loop():
            raise ValueError("Open contour")
        for i in range(len(panel.vertices)):
            vertices[name, i] = len(vertices)
        for i, e in enumerate(panel.edges):
            edges[name, i] = e
    n = 2 * len(vertices)
    # |dx|, |dy| bounded above by two nonnegative auxiliaries per vertex.
    limits = [(-CAP, CAP)] * n + [(0, CAP)] * n
    delta = {}
    for k, e in edges.items():
        if k not in free:
            delta[k] = len(limits)
            limits.append(domain(e))
    peak = len(limits)
    limits.append((0, None))
    rows, rhs, eq = [], [], []

    def bound(row, value=0.0):
        rows.append(row)
        rhs.append(value)

    for j in range(n):
        for sign in (-1, 1):
            bound([(j, sign), (j + n, -1)])
        if j % 2 == 0:
            bound([(j + n, 1), (j + n + 1, 1)], CAP)
    for k, e in edges.items():
        name, i = k
        a, b = [2 * vertices[name, r] for r in p.panels[name].endpoints[i]]
        d = e.pts[-1] - e.pts[0]
        length = e.length()
        denom = max(10.0, abs(d).sum())
        for u in DIAGONALS:
            for sign in (-1, 1):
                bound(
                    [(a + j, sign * u[j]) for j in range(2)]
                    + [(b + j, -sign * u[j]) for j in range(2)]
                    + [(peak, -denom)]
                )
        if k in free:
            bound(
                [(a + j, d[j] / length) for j in range(2)]
                + [(b + j, -d[j] / length) for j in range(2)],
                -domain(e)[0],
            )
            continue
        col = delta[k]
        inv = 1 / length if length > 1e-7 else 0.0
        for j in range(2):
            eq.append([(b + j, 1), (a + j, -1), (col, -d[j] * inv)])
        if isinstance(e, Line) or limits[col][1] == 0:
            continue
        for corner in support(e):
            for u, c in zip(DIAGONALS, corner, strict=True):
                for sign in (-1, 1):
                    bound(
                        [(a, sign * u[0]), (a + 1, sign * u[1]), (col, sign * c * inv)],
                        CAP,
                    )
    for op in ops:
        a, b = map(tuple, op[1:3])
        lo, hi = slopes(op)
        for x, y in ((lo, -1.0), (-hi, 1.0)):
            bound(
                [(delta[a], x), (delta[b], y)],
                TARGET - x * edges[a].length() - y * edges[b].length(),
            )
    size = len(limits)
    return (
        vertices,
        delta,
        {
            "A_ub": matrix(rows, size),
            "b_ub": rhs,
            "A_eq": matrix(eq, size),
            "b_eq": np.zeros(len(eq)),
            "bounds": limits,
            "method": "highs-ds",
        },
    )


def measure(p, q):
    peak = 0.0
    total = 0.0
    drift = 0.0
    for k, panel in p.panels.items():
        u = q.panels[k].vertices - panel.vertices
        movement = abs(u).sum(1)
        peak = max(peak, float(movement.max()))
        total += float(movement.sum())
        for a, b in panel.endpoints:
            size = max(10.0, abs(panel.vertices[a] - panel.vertices[b]).sum())
            drift = max(drift, float(abs(u[a] - u[b]).sum() / size))
    return {
        "peak_um": round(1000 * peak),
        "total_um": round(1000 * total),
        "drift_ppm": round(1e6 * drift),
    }


def inspect(p, ops, solution, allowed):
    if solution["radius"] != CAP or solution["turn"] is not True:
        raise ValueError("Wrong allowance")
    q = restore(p, solution)
    status = admissible(p, q, allowed)
    err = max(residual(q, op) for op in ops)
    if not np.isfinite(err) or err > 3:
        status = "residual"
    return q, {
        "status": status,
        **measure(p, q),
        "error_um": round(1000 * err) if np.isfinite(err) else None,
    }


def solve(p, ops, model, method, allowed):
    vertices, delta, kwargs = model
    n = 2 * len(vertices)
    cost = np.zeros(len(kwargs["bounds"]))
    cost[n : 2 * n] = 1.0
    if method == "relative":
        cost[-1] = 1000.0 * CAP * len(vertices)
    elif method != "move":
        raise ValueError("Unknown objective")
    result = linprog(cost, **kwargs)
    if not result.success:
        return {
            "status": "infeasible" if result.status == 2 else "numerical",
            "code": int(result.status),
        }
    x = result.x
    panels = {}
    for name, panel in p.panels.items():
        panels[name] = {
            "shift": [
                x[:n].reshape(-1, 2)[vertices[name, j]].tolist()
                for j in range(len(panel.vertices))
            ],
            "length": [
                float(x[delta[name, j]]) if (name, j) in delta else None
                for j in range(len(panel.edges))
            ],
        }
    sol = {"turn": True, "radius": CAP, "panels": panels}
    try:
        _, stats = inspect(p, ops, sol, allowed)
    except ValueError as e:
        return {"status": "numerical", "message": str(e), "solution": sol}
    return {**stats, "solution": sol}
