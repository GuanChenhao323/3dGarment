"""Conservative exclusions for unlabelled planar boundaries under rigid or similarity maps."""

from math import ceil, pi, sqrt

import numpy as np

from sewable.core.geometry import Arc, CubicBezier, Line, QuadBezier

TOL = 0.05
GUARD = 1e-5
N = 360
ANGLES = np.arange(N) * pi / N
DIRECTIONS = np.array([np.cos(ANGLES), np.sin(ANGLES)])


def samples(e):
    """Linear interpolation deviates by at most max||X''|| / (8 steps^2)."""
    if isinstance(e, Line):
        return np.asarray(e.pts)
    if isinstance(e, Arc):
        _, r, _, sweep = e._angles()
        bound = r * sweep**2
    elif isinstance(e, (QuadBezier, CubicBezier)):
        n = len(e.pts) - 1
        bound = n * (n - 1) * np.linalg.norm(np.diff(e.pts, n=2, axis=0), axis=1).max()
    else:
        raise TypeError(type(e))
    steps = max(1, ceil(sqrt(bound / (8 * TOL))))
    grid = np.linspace(0, 1, steps + 1)
    if isinstance(e, Arc):
        return np.stack([e.point(t) for t in grid])
    return e.point(grid)


def signature(edges):
    p = np.concatenate([samples(e) for e in edges])
    if not np.isfinite(p).all():
        raise ValueError("Invalid curve")
    diameter = np.linalg.norm(np.ptp(p, axis=0)) + 2 * TOL
    w = np.sort(np.ptp((p - p[0]) @ DIRECTIONS, axis=0))
    return w, diameter * pi / (2 * N)


def inventory(p):
    return tuple(
        np.stack(x)
        for x in zip(*(signature(v.edges) for v in p.panels.values()), strict=True)
    )


def bounds(src, dst, h):
    """Return necessary lower/upper source scales, shaped target panel x source panel."""
    if h < 0:
        raise ValueError("Negative distance")
    s, u = src
    t, v = dst
    s = s[None, :, :]
    t = t[:, None, :]
    below = np.zeros((t.shape[0], s.shape[1]))
    above = np.full_like(below, np.inf)
    # Rounding either the source or the target orientation is permissible.
    for ds, dt in ((u[None, :, None], 0.0), (0.0, v[:, None, None])):
        low = (t - dt - GUARD - 2 * h) / (s + ds + 2 * TOL + GUARD)
        den = s - ds - GUARD
        high = np.divide(
            t + dt + 2 * TOL + GUARD + 2 * h,
            den,
            out=np.full(np.broadcast_shapes(t.shape, s.shape), np.inf),
            where=den > 0,
        )
        below = np.maximum(below, low.max(axis=2))
        above = np.minimum(above, high.min(axis=2))
    return below, above


def candidates(src, dst, h):
    a, b = bounds(src, dst, h)
    return (a <= 1) & (b >= 1), a <= b
