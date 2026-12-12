"""Project generated offsets onto a per-vertex L1 ball with zero panel translation."""

import numpy as np


def zero_mean_l1(offsets, radius=10.0):
    """Euclidean projection. The diagonal coordinates make both constraints separable."""
    d = np.asarray(offsets, float)
    if (
        d.ndim != 2
        or d.shape[1] != 2
        or not len(d)
        or not np.isfinite(d).all()
        or not 0 <= radius < np.inf
    ):
        raise ValueError("Expected finite 2D offsets and nonnegative radius")
    basis = np.array([[1.0, 1.0], [1.0, -1.0]])
    u = d @ basis
    lo = u.min(axis=0) - radius
    hi = u.max(axis=0) + radius
    for _ in range(60):
        shift = (lo + hi) * 0.5
        positive = np.clip(u - shift, -radius, radius).sum(0) > 0
        lo = np.where(positive, shift, lo)
        hi = np.where(positive, hi, shift)
    result = np.clip(u - (lo + hi) * 0.5, -radius, radius) @ basis * 0.5
    if (
        not np.allclose(result.sum(0), 0, atol=1e-7)
        or np.max(abs(result).sum(1)) > radius + 1e-8
    ):
        raise ValueError("Projection failed")
    return result


def bounded(original, proposal):
    panels = []
    for p, q in zip(original["panels"], proposal["panels"], strict=True):
        if any(p[k] != q[k] for k in ("name", "place", "edges")):
            raise ValueError("Different drawing")
        a, b = np.array(p["verts"]), np.array(q["verts"])
        if a.shape != b.shape:
            raise ValueError("Different vertices")
        panels.append({**q, "verts": (a + zero_mean_l1(b - a)).tolist()})
    if any(original[k] != proposal[k] for k in ("meta", "stitches")):
        raise ValueError("Different plan")
    return {**proposal, "panels": panels}
