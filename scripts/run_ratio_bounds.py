"""Feasibility of a uniform A/B ratio subject to per-segment declarations and length floors."""

from math import inf, isfinite


def oriented(kind, side, r):
    # Bounds on declared-long / other at zero tolerance.
    if kind == "seam_equal":
        return 1.0, 1.0
    if side not in (0, 1) or r is None or not isfinite(r):
        raise ValueError("Invalid direction")
    if kind == "gather" and r >= 1:
        return r, r
    if kind == "ease" and r >= 0:
        return 1.0, 1.0 + r
    raise ValueError("Unsupported relation")


def interval(a, b, kind, side, r, floor, tol=3.0):
    """Union of allowed A/B for A>=floor*a, B>=floor*b, no upper limit.

    Write U for the declared first length, V for the second. The seam residual
    is at most tol iff U >= lo*(V-tol) and U <= hi*(V+tol).
    At ratio t=U/V the smallest feasible V is max(Vmin,Umin/t).
    By homogeneity both lower bounds on V must pass the two inequalities.
    """
    if not (
        isfinite(a) and isfinite(b) and a > 0 and b > 0 and 0 < floor <= 1 and tol >= 0
    ):
        raise ValueError("Invalid length or floor")
    lo, hi = oriented(kind, side, r)
    u, v = (b, a) if side else (a, b)
    u *= floor
    v *= floor
    left = max(lo * (1 - tol / v), lo * u / (u + lo * tol))
    right = hi * (1 + tol / v)
    if u > hi * tol:
        right = min(right, hi * u / (u - hi * tol))
    return (1 / right, 1 / left) if side else (left, right)


def common(rows, floor, tol=3.0):
    left, right = 0.0, inf
    for row in rows:
        lo, hi = interval(*row, floor, tol)
        left = max(left, lo)
        right = min(right, hi)
    if not rows:
        raise ValueError("Empty group")
    return left, right


def feasible(rows, floor, tol=3.0):
    left, right = common(rows, floor, tol)
    return left <= right + 1e-10
