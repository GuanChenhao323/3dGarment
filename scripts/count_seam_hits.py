"""Retain solved predictions and maximize additional threshold hits with a MILP."""

import numpy as np
from free_boundary_lengths import free_edges, restore
from guard_cut_geometry import failures
from minimum_seam_radius import domain
from scipy.optimize import linprog
from shared_lengths import DIAGONALS, TARGET, matrix, slopes, support
from solve_local_seam_graph import residual

from sewable.core.geometry import Line
from sewable.solver import SolverConfig
from sewable.solver.solve import _degenerate_edges


def optimize(p, ops, current=None):
    """No current drawing selects the diagnostic minimum-radius LP at 2.99 mm."""
    # Mirror the frozen free_boundary_lengths closure and displacement polytope.
    hard = current is None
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
    limits.append((0.0, budget) if hard else (budget, budget))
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

    soft = {}
    binary = []
    bound = 0.02 * budget * len(vertices)
    for i, op in enumerate(ops):
        a, b = map(tuple, op[1:3])
        lo, hi = slopes(op)
        gap = 0.0 if op[0] != "seam_equal" else TARGET
        if not hard:
            cap = float(current[i])
            # Bound the gap variable by an actually attained residual. Its excess
            # over TARGET is a valid per-seam big M, independent of coordinates.
            cap = max(gap, cap)
            slack = len(limits)
            limits.append((0.0, cap - gap))
            soft[slack] = 1.0
            bound += cap - gap
            if cap > 3:
                switch = len(limits)
                binary.append(switch)
                limits.append((0.0, 1.0))
                limit([(slack, 1.0), (switch, TARGET - cap)], TARGET - gap)
        for x, y in ((lo, -1.0), (-hi, 1.0)):
            r = [(delta[a], x), (delta[b], y)]
            if not hard:
                r.append((slack, -1.0))
            limit(
                r,
                (TARGET if hard else gap)
                - x * edges[a].length()
                - y * edges[b].length(),
            )
    size = len(limits)
    cost = np.zeros(size)
    integrality = np.zeros(size, dtype=int)
    if hard:
        cost[radius] = 1.0
    else:
        cost[: 2 * n] = 0.02
        cost[list(soft)] = 1.0
        cost[binary] = bound + 1
        integrality[binary] = 1
    result = linprog(
        cost,
        A_ub=matrix(rows, size),
        b_ub=rhs,
        A_eq=matrix(equations, size),
        b_eq=np.zeros(len(equations)),
        bounds=limits,
        method="highs",
        integrality=integrality,
        options={"mip_rel_gap": 0.0, "time_limit": 8.0},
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
    return {"turn": True, "radius": float(x[radius]), "panels": panels}


def extend(p, ops, baseline):
    q = restore(p, **baseline["step"])
    before = np.array([residual(q, t) for t in ops])
    misses = int((before > 3).sum())

    def outcome(reason, event=baseline, gain=0):
        return {"event": event, "reason": reason, "misses": misses, "gain": gain}

    if not misses:
        return outcome("complete")
    try:
        solution = optimize(p, ops, before)
        candidate = restore(p, solution)
    except (RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
        return {**outcome("failed"), "error": str(exc)}
    after = np.array([residual(candidate, t) for t in ops])
    if np.any((before <= 3) & (after > 3)) or np.any(
        (before > 3) & (after > before + 1e-5)
    ):
        return outcome("numerical")
    gain = misses - int((after > 3).sum())
    if gain <= 0:
        return outcome("no_gain")
    if _degenerate_edges(candidate, SolverConfig().min_edge_mm, p) or failures(
        candidate
    ) - failures(p):
        return outcome("guard")
    return outcome(
        "accepted",
        {"status": "ok", "step": {"solution": solution, "factor": 1.0}},
        gain,
    )
