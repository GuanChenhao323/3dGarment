"""Closed contours with a shared sewing length and rotatable unstitched straight edges."""

import math

import numpy as np
from guard_cut_geometry import failures
from minimum_seam_radius import domain
from scipy.optimize import linprog
from shared_lengths import DIAGONALS, TARGET, matrix, slopes, support
from solve_local_seam_graph import residual

from sewable.core.geometry import Arc, Line
from sewable.solver import SolverConfig
from sewable.solver.solve import _degenerate_edges


def free_edges(p):
    used = {tuple(k) for s in p.stitches for k in (s.a, s.b)}
    return {
        (name, j)
        for name, panel in p.panels.items()
        for j, e in enumerate(panel.edges)
        if isinstance(e, Line) and e.length() > 1e-7 and (name, j) not in used
    }


def optimize(p, ops, *, turn=True, hard=False, interior=False, budget=10.0):
    """Hard mode minimizes the maximum radius, soft mode uses the original motion cost."""
    if not 0 <= budget < math.inf or hard and interior:
        raise ValueError("Invalid solve")
    free = free_edges(p) if turn else set()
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
    limits = [(0.0, None if hard else budget)] * (2 * n)
    delta = {}
    for k, e in edges.items():
        if k not in free:
            delta[k] = len(limits)
            limits.append(domain(e))
    radius = len(limits)
    limits.append((0.0, None) if hard else (budget, budget))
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
    for op in ops:
        a, b = map(tuple, op[1:3])
        lo, hi = slopes(op)
        threshold = (
            3.0 if hard else (0.0 if interior and op[0] != "seam_equal" else TARGET)
        )
        slack = []
        if not hard:
            before = residual(p, op)
            slack = [(len(limits), -1.0)]
            limits.append((0.0, max(0.0, before - threshold) if before <= 3 else None))
        for x, y in ((lo, -1.0), (-hi, 1.0)):
            limit(
                [(delta[a], x), (delta[b], y)] + slack,
                threshold - x * edges[a].length() - y * edges[b].length(),
            )
    size = len(limits)
    cost = np.zeros(size)
    if hard:
        cost[radius] = 1.0
    else:
        cost[: 2 * n] = 0.02
        cost[radius + 1 :] = 1.0
    result = linprog(
        cost,
        A_ub=matrix(rows, size),
        b_ub=rhs,
        A_eq=matrix(equations, size),
        b_eq=np.zeros(len(equations)),
        bounds=limits,
        method="highs-ds",
    )
    if hard and result.status == 2:
        return None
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
    return {"turn": turn, "radius": float(x[radius]), "panels": panels}


def restore(p, solution, factor=1.0):
    if not 0 <= factor <= 1:
        raise ValueError("Invalid factor")
    if not factor:
        return p
    free = free_edges(p) if solution["turn"] else set()
    q = p.copy()
    radius = solution["radius"]
    if set(solution["panels"]) != set(p.panels) or not 0 <= radius < math.inf:
        raise ValueError("Invalid replay")
    for name, panel in q.panels.items():
        orig = p.panels[name]
        data = solution["panels"][name]
        move = factor * np.array(data["shift"])
        if (
            move.shape != orig.vertices.shape
            or not np.isfinite(move).all()
            or abs(move).sum(1).max() > radius + 1e-5
        ):
            raise ValueError("Vertex motion")
        panel.vertices[:] = orig.vertices + move
        panel.sync_edges()
        for j, (e, base, (a, b), dl) in enumerate(
            zip(panel.edges, orig.edges, panel.endpoints, data["length"], strict=True)
        ):
            length = base.length()
            d = base.pts[-1] - base.pts[0]
            if (dl is None) != ((name, j) in free):
                raise ValueError("Wrong free edge")
            if dl is None:
                if d @ (move[b] - move[a]) / length < domain(base)[0] - 1e-5:
                    raise ValueError("Inverted edge")
                continue
            lower, upper = domain(base)
            if dl < lower - 1e-5 or (upper is not None and abs(dl) > 1e-7):
                raise ValueError("Scale bound")
            h = factor * dl
            s = h / length if length > 1e-7 else 0.0
            if not np.allclose(move[b] - move[a], s * d, rtol=0, atol=1e-5):
                raise ValueError("Inconsistent edge direction")
            if (
                s
                and np.max(abs(move[a] @ DIAGONALS.T + s * support(base)))
                > radius + 1e-5
            ):
                raise ValueError("Curve motion")
            for k in range(1, len(base.pts) - 1):
                e.pts[k] = base.pts[k] + move[a] + s * (base.pts[k] - base.pts[0])
            if isinstance(base, Arc):
                e.radius = base.radius * (1 + s)
            if not math.isclose(e.length(), length + h, rel_tol=1e-8, abs_tol=1e-5):
                raise ValueError("Inconsistent edge length")
    return q


def decode(p, ops, *, turn, interior):
    target = np.array(
        [0.0 if interior and op[0] != "seam_equal" else TARGET for op in ops]
    )
    before = np.array([residual(p, op) for op in ops])
    if not len(ops) or np.all(before <= np.where(target == 0, 0.0, 3.0)):
        return p, {"solution": None, "factor": 0.0}
    solution = optimize(p, ops, turn=turn, interior=interior)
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
