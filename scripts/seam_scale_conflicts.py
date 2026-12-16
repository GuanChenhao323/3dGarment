"""Minimum relative shortening needed to satisfy two programs at one seam."""

from math import inf, isfinite

from local_request_conflict import rows


def corner(key, requests, tol=3.0):
    """Greatest feasible length pair or None for common rays of unbounded size."""
    if not requests or tol < 0:
        raise ValueError("Expected nonempty programs and nonnegative tolerance")
    if len(key) != 2 or key[0] == key[1]:
        raise ValueError("Expected distinct seam operands")
    canonical = tuple(sorted(key))
    lower = []
    upper = []
    for op in requests:
        for a, b in rows(op, canonical):
            if not a * b < 0:
                raise ValueError("Both edges must contribute with opposite signs")
            # a*x + b*y <= tol
            (lower if b < 0 else upper).append((-a / b, tol / b))
    xmax = min(
        ((d - b) / (m - n) for m, b in lower for n, d in upper if m > n), default=inf
    )
    if not isfinite(xmax):
        return None
    ymax = min(n * xmax + d for n, d in upper)
    if (
        xmax < 0
        or ymax < 0
        or any(m * xmax + b > ymax + 1e-6 * max(1, ymax) for m, b in lower)
    ):
        raise ValueError("Inconsistent seam halfspaces")
    return (xmax, ymax) if tuple(key) == canonical else (ymax, xmax)


def loss(key, requests, lengths, tol=3.0):
    """Lower bound on worst fractional shortening, even with unlimited extension."""
    if len(lengths) != 2 or not all(isfinite(x) and x > 0 for x in lengths):
        raise ValueError("Expected two positive starting lengths")
    top = corner(key, requests, tol)
    if top is None:
        return 0.0
    return max(0.0, 1.0 - min(a / b for a, b in zip(top, lengths, strict=True)))
