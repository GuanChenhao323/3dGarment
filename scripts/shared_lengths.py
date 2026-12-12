"""Shared finished lengths with direction-preserving closure on arbitrary cyclic panels."""

import math

import numpy as np
from guard_cut_geometry import failures
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from solve_local_seam_graph import residual

from sewable.core.geometry import Arc
from sewable.solver import SolverConfig
from sewable.solver.solve import _degenerate_edges

DIAGONALS = np.array([[1.0, 1.0], [1.0, -1.0]])
TARGET = 2.99


def support(edge):
    """Range of the two diagonal coordinates relative to the first endpoint.

    Bezier control hulls are conservative. A circular arc can attain an
    extremum only at an endpoint or where its radius parallels a diagonal.
    """
    points = list(edge.pts)
    if isinstance(edge, Arc):
        center, radius, start, sweep = edge._angles()
        for theta in (math.pi / 4 + k * math.pi / 2 for k in range(4)):
            if (math.copysign(1, sweep) * (theta - start)) % (2 * math.pi) <= abs(
                sweep
            ) + 1e-10:
                points.append(
                    center + radius * np.array([math.cos(theta), math.sin(theta)])
                )
    v = (np.asarray(points) - edge.pts[0]) @ DIAGONALS.T
    return np.stack([v.min(0), v.max(0)])


def slopes(op):
    if op[0] == "seam_equal":
        return 1.0, 1.0
    if op[0] == "ease" and op[3] >= 0:
        return 1 / (1 + op[3]), 1.0
    if op[0] == "gather" and op[3] > 0:
        return 1 / op[3], 1 / op[3]
    raise ValueError("Invalid operation")


def matrix(rows, n):
    coeff = [(i, j, v) for i, row in enumerate(rows) for j, v in row if v]
    if not coeff:
        return coo_matrix((len(rows), n)).tocsr()
    i, j, v = zip(*coeff, strict=True)
    return coo_matrix((v, (i, j)), shape=(len(rows), n)).tocsr()


def solve_lengths(p, ops, budget=10.0):
    if not 0 <= budget < math.inf:
        raise ValueError("Invalid movement budget")
    if not ops or not budget or all(residual(p, op) <= 3 for op in ops):
        return {}
    # Separate positive and negative displacement variables, signed changes
    # in raw arc length, and one nonnegative excess per stitched pair.
    edges = {}
    vert = {}
    for name, panel in sorted(p.panels.items()):
        if not panel.is_loop():
            raise ValueError("Open panel")
        for j in range(len(panel.vertices)):
            vert[name, j] = 2 * len(vert)
        for j in range(len(panel.edges)):
            edges[name, j] = len(edges)
    n = 2 * len(vert)
    limits = [(0.0, budget)] * (2 * n)
    rows = []
    rhs = []
    eq = []
    lengths = {}

    def shift(i, k, c=1.0):
        return [(i + k, c), (i + k + n, -c)]

    for i in vert.values():
        rows.append([(j, 1.0) for j in (i, i + 1, i + n, i + 1 + n)])
        rhs.append(budget)
    for key, ix in edges.items():
        name, j = key
        edge = p.edge(key)
        a, b = [vert[name, k] for k in p.panels[name].endpoints[j]]
        col = 2 * n + ix
        length = edge.length()
        lengths[key] = length
        # A diameter-clamped arc in the geometry library has an absolute
        # radius floor. Translate these arcs only, to keep the scaling law exact.
        fixed = length <= 1e-7 or (
            isinstance(edge, Arc) and edge.radius <= edge.chord() / 2 + 1e-6
        )
        minimum = min(length, max(0.05 * length, SolverConfig().min_edge_mm + 1e-5))
        limits.append((0.0, 0.0) if fixed else (minimum - length, None))
        chord = edge.pts[-1] - edge.pts[0]
        for k in range(2):
            eq.append(
                shift(b, k)
                + shift(a, k, -1.0)
                + [(col, 0.0 if fixed else -chord[k] / length)]
            )
        if fixed or edge.kind == "line":
            continue
        for corner in support(edge):
            for u, value in zip(DIAGONALS, corner, strict=True):
                row = shift(a, 0, u[0]) + shift(a, 1, u[1]) + [(col, value / length)]
                rows.extend([row, [(j, -v) for j, v in row]])
                rhs.extend([budget, budget])
    for op in ops:
        a, b = map(tuple, op[1:3])
        # Eliminate the finished length z using z = L_b + delta_b.
        # Constrain z to the interval [lo*L_a',hi*L_a'] up to tolerance and slack.
        lo, hi = slopes(op)
        slack = len(limits)
        before = residual(p, op)
        limits.append((0.0, max(0.0, before - TARGET)) if before <= 3 else (0.0, None))
        for ca, cb in ((lo, -1.0), (-hi, 1.0)):
            rows.append([(2 * n + edges[a], ca), (2 * n + edges[b], cb), (slack, -1.0)])
            rhs.append(TARGET - ca * lengths[a] - cb * lengths[b])
    cost = np.r_[np.full(2 * n, 0.02), np.zeros(len(edges)), np.ones(len(ops))]
    result = linprog(
        cost,
        A_ub=matrix(rows, len(cost)),
        b_ub=rhs,
        A_eq=matrix(eq, len(cost)),
        b_eq=np.zeros(len(eq)),
        bounds=limits,
        method="highs-ds",
    )
    if not result.success:
        raise RuntimeError(result.message)
    v = result.x[:n] - result.x[n : 2 * n]
    return {
        name: {
            "shift": [
                v[vert[name, i] : vert[name, i] + 2].tolist()
                for i in range(len(panel.vertices))
            ],
            "length": [
                float(result.x[2 * n + edges[name, i]]) for i in range(len(panel.edges))
            ],
        }
        for name, panel in p.panels.items()
    }


def materialize(p, solution, factor=1.0, budget=10.0):
    if not 0 <= factor <= 1:
        raise ValueError("Invalid scale")
    if not solution or not factor:
        return p
    if set(solution) != set(p.panels):
        raise ValueError("Incomplete solution")
    q = p.copy()
    for name, panel in q.panels.items():
        base = p.panels[name]
        v = np.asarray(solution[name]["shift"]) * factor
        if (
            v.shape != base.vertices.shape
            or not np.isfinite(v).all()
            or abs(v).sum(1).max() > budget + 1e-5
        ):
            raise ValueError("Bad vertex step")
        panel.vertices[:] = base.vertices + v
        for edge, prev, (a, b), dl in zip(
            panel.edges,
            base.edges,
            panel.endpoints,
            solution[name]["length"],
            strict=True,
        ):
            length = prev.length()
            k = factor * dl / length if length > 1e-7 else 0.0
            if k <= -1 or not np.allclose(
                v[b] - v[a], k * (prev.pts[-1] - prev.pts[0]), rtol=0, atol=1e-5
            ):
                raise ValueError("Closure error")
            if (
                k
                and np.max(abs(v[a] @ DIAGONALS.T + k * support(prev))) > budget + 1e-5
            ):
                raise ValueError("Curve moved too far")
            if isinstance(edge, Arc):
                edge.radius = prev.radius * (1 + k)
            for j in range(1, len(edge.pts) - 1):
                edge.pts[j] = prev.pts[j] + v[a] + k * (prev.pts[j] - prev.pts[0])
        panel.sync_edges()
        for x, y, dl in zip(
            panel.edges, base.edges, solution[name]["length"], strict=True
        ):
            if not math.isclose(
                x.length(), y.length() + factor * dl, rel_tol=1e-8, abs_tol=1e-5
            ):
                raise ValueError("Length mismatch")
    return q


def decode(p, ops, budget=10.0):
    solution = solve_lengths(p, ops, budget)
    if not solution:
        return p, {"solution": {}, "factor": 0.0}
    before = np.array([residual(p, t) for t in ops])
    initial = failures(p)
    for scale in (1.0, 0.5, 0.25, 0.125):
        q = materialize(p, solution, scale, budget)
        after = np.array([residual(q, t) for t in ops])
        if np.any((before <= 3) & (after > 3)):
            continue
        if (
            np.maximum(after - TARGET, 0).sum()
            >= np.maximum(before - TARGET, 0).sum() - 1e-7
        ):
            continue
        if _degenerate_edges(q, SolverConfig().min_edge_mm, p) or failures(q) - initial:
            continue
        return q, {"solution": solution, "factor": scale}
    return p, {"solution": solution, "factor": 0.0}
