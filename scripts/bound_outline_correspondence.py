"""Bound the largest displacement at corresponding curve parameters in millimetres."""

import math
import numpy as np


def second_derivative_bound(edge):
    if edge.kind == "arc":
        _, radius, _, sweep = edge._angles()
        return radius * sweep**2
    p = np.asarray(edge.pts)
    degree = len(p) - 1
    if degree == 1:
        return 0.
    return degree * (degree - 1) * np.linalg.norm(np.diff(p, n=2, axis=0), axis=1).max()


def evaluate(edge, t):
    p = np.asarray(edge.pts)
    if edge.kind == "arc":
        center, radius, start, sweep = edge._angles()
        a = start + sweep * t
        return center + radius * np.column_stack((np.cos(a), np.sin(a)))
    if edge.kind == "line":
        return p[0] + t[:, None] * (p[1] - p[0])
    return edge.basis(t).T @ p


def panel_bounds(pattern, target, tolerance=.001):
    if pattern.panels.keys() != target.panels.keys():
        raise ValueError("Different panel set")
    result = {}
    for name, panel in pattern.panels.items():
        ref = target.panels[name]
        if panel.endpoints != ref.endpoints:
            raise ValueError("Different edge correspondence")
        lower = upper = 0.
        worst = None
        for i, (a, b) in enumerate(zip(panel.edges, ref.edges, strict=True)):
            if a.kind == b.kind and np.array_equal(a.pts, b.pts):
                if a.kind != "arc" or (a.radius, a.large_arc, a.center_side) == (b.radius, b.large_arc, b.center_side):
                    continue
            curvature = second_derivative_bound(a) + second_derivative_bound(b)
            # The vector interpolation remainder has norm <= max||d''|| h^2/8.
            # The norm of a linear interpolant takes its maximum at an endpoint.
            n = max(1, math.ceil(math.sqrt(curvature / (8 * tolerance))))
            t = np.linspace(0., 1., n + 1)
            values = np.linalg.norm(evaluate(a, t) - evaluate(b, t), axis=1)
            peak = int(values.argmax())
            err = float(values[peak])
            upper = max(upper, err + curvature / (8*n*n))
            if err > lower:
                lower, worst = err, {"edge": i, "t": float(t[peak])}
        result[name] = {"lower_mm": lower, "upper_mm": upper, "witness": worst}
    return result
