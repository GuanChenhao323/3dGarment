"""Exact posterior and median-centered gather losses on the frozen movement domain."""

import numpy as np
from free_boundary_lengths import free_edges, restore
from guard_cut_geometry import failures
from minimum_seam_radius import domain
from scipy.optimize import linprog
from shared_lengths import DIAGONALS, TARGET, matrix, support
from solve_local_seam_graph import residual
from train_inverse_gather import GRID

from sewable.core.geometry import Line
from sewable.solver import SolverConfig
from sewable.solver.solve import _degenerate_edges

MODES = ("half", "expected", "regret")


def planes(weights, m, centered):
    """Planes xD+yB for E|uD-B|, optionally subtracting D E|u-m|."""
    p = np.asarray(weights, float)
    if (
        p.shape != GRID.shape
        or not np.isfinite(p).all()
        or p.min() < 0
        or abs(p.sum() - 1) > 1e-5
    ):
        raise ValueError("Invalid probability law")
    p = p / p.sum()
    if max(p[GRID < m - 1e-10].sum(), p[GRID > m + 1e-10].sum()) > 0.5000001:
        raise ValueError("Changed median")
    cdf = np.r_[0.0, np.cumsum(p)]
    moment = np.r_[0.0, np.cumsum(p * GRID)]
    adjustment = p @ np.abs(GRID - m) if centered else 0.0
    return np.column_stack([moment[-1] - 2 * moment - adjustment, 2 * cdf - 1])


def optimize(p, ops, laws, mode):
    if mode not in (*MODES, "median"):
        raise ValueError("Unknown objective")
    # Reproduce the geometry constraints of free_boundary_lengths.optimize.
    # Keeping the original file intact permits hash-checked replay of the controls.
    budget = 10.0
    free = free_edges(p)
    vertices = {}
    edges = {}
    for name, panel in sorted(p.panels.items()):
        if not panel.is_loop():
            raise ValueError("Open contour")
        for i in range(len(panel.vertices)):
            vertices[name, i] = len(vertices)
        for i, edge in enumerate(panel.edges):
            edges[name, i] = edge
    if any(tuple(k) in free for op in ops for k in op[1:3]):
        raise ValueError("Free edge cannot carry a rule")
    # Split vertex motions into positive and negative parts along each Cartesian axis.
    n = 2 * len(vertices)
    limits = [(0.0, budget)] * (2 * n)
    delta = {}
    for k, e in edges.items():
        if k not in free:
            delta[k] = len(limits)
            limits.append(domain(e))
    radius = len(limits)
    limits.append((budget, budget))
    rows = []
    rhs = []
    equations = []

    def limit(row, val=0.0):
        rows.append(row)
        rhs.append(val)

    def shift(i, axis, weight):
        j = 2 * i + axis
        return [(j, weight), (j + n, -weight)]

    for i in vertices.values():
        j = 2 * i
        limit([(j, 1.0), (j + 1, 1.0), (j + n, 1.0), (j + n + 1, 1.0), (radius, -1.0)])
    for k, e in edges.items():
        name, j = k
        a, b = [vertices[name, i] for i in p.panels[name].endpoints[j]]
        length = e.length()
        chord = e.pts[-1] - e.pts[0]
        if k in free:
            # The signed projection is a lower bound on the new straight edge length.
            row = []
            for axis, w in enumerate(chord / length):
                row.extend(shift(a, axis, w) + shift(b, axis, -w))
            limit(row, -domain(e)[0])
            continue
        col = delta[k]
        inv = 1.0 / length if length > 1e-7 else 0.0
        for axis in range(2):
            equations.append(
                shift(b, axis, 1.0) + shift(a, axis, -1.0) + [(col, -chord[axis] * inv)]
            )
        if isinstance(e, Line) or limits[col][1] == 0:
            continue
        for corner in support(e):
            for u, c in zip(DIAGONALS, corner, strict=True):
                r = shift(a, 0, u[0]) + shift(a, 1, u[1]) + [(col, c * inv)]
                for sign in (1.0, -1.0):
                    limit(
                        [(index, sign * value) for index, value in r] + [(radius, -1.0)]
                    )

    costs = []
    for op, w in zip(ops, laws, strict=True):
        a, b = map(tuple, op[1:3])
        gather = op[0] == "gather"
        if gather != (w is not None) or op[0] not in ("gather", "seam_equal"):
            raise ValueError("Wrong rule")
        m = 1 / op[3] if gather else 1.0
        target = 0.0 if gather else TARGET
        before = residual(p, op)
        point = ((m, -1.0), (-m, 1.0))
        distributed = gather and mode in ("expected", "regret")
        facets = planes(w, m, mode == "regret") if distributed else point
        cap = max(0.0, before - target) if before <= 3 else None
        slack = len(limits)
        limits.append((0.0, None if distributed else cap))
        costs.append(0.5 if gather and mode == "half" else 1.0)
        d, r = edges[a].length(), edges[b].length()
        for x, y in facets:
            limit([(delta[a], x), (delta[b], y), (slack, -1.0)], target - x * d - y * r)
        if distributed and cap is not None:
            for x, y in point:
                limit([(delta[a], x), (delta[b], y)], cap - x * d - y * r)
    size = len(limits)
    cost = np.zeros(size)
    cost[: 2 * n] = 0.02
    cost[radius + 1 :] = costs
    result = linprog(
        cost,
        A_ub=matrix(rows, size),
        b_ub=rhs,
        A_eq=matrix(equations, size),
        b_eq=np.zeros(len(equations)),
        bounds=limits,
        method="highs-ds",
    )
    if not result.success:
        raise RuntimeError(result.message)
    x = result.x
    move = (x[:n] - x[n : 2 * n]).reshape(-1, 2)
    panels = {}
    for name, panel in p.panels.items():
        panels[name] = {
            "shift": [
                move[vertices[name, i]].tolist() for i in range(len(panel.vertices))
            ],
            "length": [
                None if (name, i) in free else float(x[delta[name, i]])
                for i in range(len(panel.edges))
            ],
        }
    return {"turn": True, "radius": float(x[radius]), "panels": panels}


def decode(p, ops, laws, mode):
    target = np.array([0.0 if op[0] != "seam_equal" else TARGET for op in ops])
    before = np.array([residual(p, op) for op in ops])
    if not len(ops) or np.all(before <= np.where(target == 0, 0.0, 3.0)):
        return p, {"solution": None, "factor": 0.0}
    solution = optimize(p, ops, laws, mode)
    initial = failures(p)
    for scale in (1.0, 0.5, 0.25, 0.125):
        q = restore(p, solution, scale)
        after = np.array([residual(q, op) for op in ops])
        if np.any((before <= 3) & (after > 3)):
            continue
        if (
            np.maximum(after - target, 0).sum()
            >= np.maximum(before - target, 0).sum() - 1e-7
        ):
            continue
        if _degenerate_edges(q, SolverConfig().min_edge_mm, p) or failures(q) - initial:
            continue
        return q, {"solution": solution, "factor": scale}
    return p, {"solution": solution, "factor": 0.0}
