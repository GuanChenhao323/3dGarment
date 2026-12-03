"""Bound the edge-wise Hausdorff distance with corresponding endpoints in millimetres."""

import math

import numpy as np
from scipy.spatial import cKDTree


def samples(edge, radius):
    if edge.kind == "arc":
        center, r, start, sweep = edge._angles()
        speed = r * abs(sweep)
    else:
        steps = np.diff(edge.pts, axis=0)
        speed = len(steps) * np.linalg.norm(steps, axis=1).max()
    n = max(1, math.ceil(speed / (2 * radius)))
    t = np.linspace(0, 1, n + 1)
    if edge.kind == "arc":
        angle = start + sweep * t
        points = center + r * np.column_stack((np.cos(angle), np.sin(angle)))
    elif edge.kind == "line":
        points = edge.start + t[:, None] * (edge.end - edge.start)
    else:
        points = edge.basis(t).T @ np.asarray(edge.pts)
    return points, speed / (2 * n)


def edge_bounds(a, b, radius, current):
    if a.kind != b.kind:
        raise ValueError("Changed edge representation")
    ends = max(np.linalg.norm(a.start - b.start), np.linalg.norm(a.end - b.end))
    if a.kind == "line":
        return ends, ends
    if a.kind != "arc":
        # The Bernstein basis is nonnegative and sums to one.
        upper = np.linalg.norm(np.asarray(a.pts) - b.pts, axis=1).max()
        if upper <= max(current, ends) + 1e-10:
            return ends, upper
    elif (
        a.radius == b.radius
        and a.center_side == b.center_side
        and a.large_arc == b.large_arc
        and ends == 0
    ):
        return 0.0, 0.0
    p, ep = samples(a, radius)
    q, eq = samples(b, radius)
    pq = cKDTree(q).query(p)[0].max()
    qp = cKDTree(p).query(q)[0].max()
    low = max(ends, pq - eq, qp - ep)
    high = max(ends, pq + ep, qp + eq)
    return low, min(high, upper) if a.kind != "arc" else high


def contour_bounds(a, b):
    if a.panels.keys() != b.panels.keys():
        raise ValueError("Changed panel labels")
    for radius in (0.12, 0.025, 0.005):
        low = high = 0.0
        for name, p in a.panels.items():
            q = b.panels[name]
            if not np.array_equal(p.endpoints, q.endpoints):
                raise ValueError("Changed edge correspondence")
            for e, f in zip(p.edges, q.edges, strict=True):
                lower, upper = edge_bounds(e, f, radius, low)
                low = max(low, lower)
                high = max(high, upper)
        if high <= 3 or low > 3:
            break
    return {
        "low": low,
        "high": high,
        "within": int(high <= 3),
        "undecided": int(low <= 3 < high),
    }
