"""Outward length intervals with movable control points and a fixed pointwise envelope."""

from itertools import product

import numpy as np
from scipy.optimize import minimize
from seam_reach import length_interval

from sewable.core.geometry import GL_T, GL_W, Arc, CubicBezier, Line, QuadBezier

ROT = np.array([[1.0, 1.0], [1.0, -1.0]])
CORNERS = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])


def elevated(edge):
    if isinstance(edge, (CubicBezier, Arc)):
        return edge
    p = edge.pts
    if isinstance(edge, Line):
        return CubicBezier(p[0], (2 * p[0] + p[1]) / 3, (p[0] + 2 * p[1]) / 3, p[1])
    if isinstance(edge, QuadBezier):
        return CubicBezier(p[0], (p[0] + 2 * p[1]) / 3, (p[2] + 2 * p[1]) / 3, p[2])
    raise TypeError(type(edge))


def envelope(edge, ra, rb, r=10.0):
    if min(ra, rb, r) < 0:
        raise ValueError("Negative radius")
    if isinstance(edge, (Line, Arc)):
        low, high = length_interval(edge, ra, rb)
        return [float(low), float(high), float(low), float(high)]
    if not isinstance(edge, (QuadBezier, CubicBezier)):
        raise TypeError(type(edge))
    p = np.array(edge.pts)
    radii = np.array([ra, *([r] * (len(p) - 2)), rb], float)
    basis = edge.dbasis(GL_T).T
    offsets = np.array(
        list(product(*(v * CORNERS if v else np.zeros((1, 2)) for v in radii)))
    )
    candidates = p + offsets
    lengths = np.linalg.norm(basis @ candidates, axis=-1) @ GL_W
    idx = int(np.argmax(lengths))
    high = float(lengths[idx])
    witness = type(edge)(*candidates[idx]).length()

    # Optimize in sum/difference coordinates. The search supplies only a tangent location.
    def value(a):
        tangents = basis @ (p + 0.5 * (a.reshape(-1, 2) @ ROT))
        speeds = np.linalg.norm(tangents, axis=1)
        units = tangents / np.maximum(speeds[:, None], 1e-12)
        return float(speeds @ GL_W), (
            0.5 * basis.T @ (GL_W[:, None] * units) @ ROT
        ).ravel()

    box = np.repeat(radii, 2)
    result = minimize(
        value,
        np.zeros_like(box),
        jac=True,
        method="L-BFGS-B",
        bounds=list(zip(-box, box, strict=True)),
        options={"ftol": 1e-14, "gtol": 1e-10, "maxiter": 100},
    )
    a = np.clip(result.x, -box, box)
    q = p + 0.5 * (a.reshape(-1, 2) @ ROT)
    # Any unit-ball field gives a lower bound by duality. No convergence assumption.
    v = basis @ q
    u = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    g = basis.T @ (GL_W[:, None] * u)
    low = max(0.0, float((p * g).sum() - radii @ np.abs(g).max(axis=1)))
    small = type(edge)(*q).length()
    if (
        not np.isfinite([low, small, high, witness]).all()
        or abs(high - witness) > 1e-7
        or low > small + 1e-7
        or small > high + 1e-7
        or np.max(np.abs(q - p).sum(axis=1) - radii) > 1e-7
    ):
        raise ValueError("Inconsistent bounds")
    return [low, high, float(small), float(witness)]
