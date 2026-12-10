"""One bounded scale per free-form panel, driven only by received seam relations."""

import numpy as np
from scipy.optimize import linprog

from sewable.core.geometry import Arc


def envelopes(panel):
    center = panel.vertices.mean(axis=0)
    radius = max(np.linalg.norm(p - center) for e in panel.edges for p in e.pts)
    for edge in panel.edges:
        if isinstance(edge, Arc):
            origin, r, _ = edge._geom()
            radius = max(radius, np.linalg.norm(origin - center) + r)
    return center, max(radius, 1e-6)


def apply_scale(panel, center, scale):
    panel.vertices = center + scale * (panel.vertices - center)
    for edge in panel.edges:
        for i in range(1, len(edge.pts) - 1):
            edge.pts[i] = center + scale * (edge.pts[i] - center)
        if isinstance(edge, Arc):
            edge.radius *= scale
    panel.sync_edges()


def solve_scales(pattern, ops):
    """Minimize excess seam residual and displacement under a common positive scale per panel."""
    names = sorted(pattern.panels)
    indices = {name: i for i, name in enumerate(names)}
    n = len(names)
    bounds = [envelopes(pattern.panels[k]) for k in names]
    radii = np.array([r for _, r in bounds])
    # Variables are signed maximum motions in mm, absolute motions, then per-seam slack.
    size = 2 * n + len(ops)
    rows, rhs = [], []
    for i in range(n):
        for sign in (-1, 1):
            row = np.zeros(size)
            row[i], row[n + i] = sign, -1
            rows.append(row)
            rhs.append(0)
    for j, op in enumerate(ops):
        a, b = (tuple(x) for x in op[1:3])
        la, lb = (pattern.edge(ref).length() for ref in (a, b))
        # Each side has an affine length in its panel's signed maximum motion.
        if op[0] == "gather":
            la /= op[3]
        upper = la / (1 + op[3]) if op[0] == "ease" else la
        for left, right in ((upper, -lb), (-la, lb)):
            row = np.zeros(size)
            for key, length in ((a, left), (b, right)):
                i = indices[key[0]]
                row[i] += length / radii[i]
            row[2 * n + j] = -1
            rows.append(row)
            rhs.append(2.99 - left - right)
    limits = [(-min(10.0, 0.5 * r), min(10.0, 0.5 * r)) for r in radii]
    cost = np.r_[np.zeros(n), np.full(n, 0.02), np.ones(len(ops))]
    result = linprog(
        cost,
        A_ub=rows,
        b_ub=rhs,
        bounds=limits + [(0, None)] * (n + len(ops)),
        method="highs-ds",
    )
    if not result.success:
        raise RuntimeError(result.message)
    out = pattern.copy()
    for i, name in enumerate(names):
        delta = result.x[i] / radii[i]
        if abs(delta) > 1e-10:
            apply_scale(out.panels[name], bounds[i][0], 1 + delta)
    return out
