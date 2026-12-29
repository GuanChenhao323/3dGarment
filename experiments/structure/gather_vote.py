"""Find a ratio covered by as many closed training intervals as possible."""

import math

import numpy as np


def bounds(ratios, lengths):
    low, high = 1.1, 3.0
    for r, length in zip(ratios, lengths, strict=True):
        if not math.isfinite(length) or length < 0 or not math.isfinite(r) or r <= 0:
            raise ValueError("Invalid receiver")
        if length:
            low = max(low, r * (1 - 3 / length))
            high = min(high, r * (1 + 3 / length))
    return low, high


def mode(rows, center):
    a = np.asarray(rows, dtype=float).reshape(-1, 2)
    if not np.isfinite(a).all() or not math.isfinite(center):
        raise ValueError("Nonfinite")
    a = a[a[:, 0] <= a[:, 1]]
    if not len(a):
        return None, 0
    starts = np.sort(a[:, 0])
    ends = np.sort(a[:, 1])
    hits = np.searchsorted(starts, starts, side="right") - np.searchsorted(
        ends, starts, side="left"
    )
    count = int(hits.max())
    left = np.unique(starts[hits == count])
    right = ends[np.searchsorted(ends, left, side="left")]
    mid = (left + right) / 2
    best = min(mid, key=lambda x: (abs(math.log(x) - center), x))
    if int(((a[:, 0] <= best) & (a[:, 1] >= best)).sum()) != count:
        raise ValueError("Invalid mode")
    return float(best), count


def window(x, band):
    if band is None:
        return x
    start = (0, 2, 5, 7)[band] * 120
    return x[..., start : start + 600]


def neighbors(train, query, band):
    a = window(train, band)
    b = window(query, band)
    dist = np.sum((a - b) ** 2, axis=1, dtype=np.float64)
    if not np.isfinite(dist).all():
        raise ValueError("Nonfinite distance")
    return np.argsort(dist, kind="stable")[:32]


def donor(code, flag):
    """Map the declared stitch side to the sorted panel pair."""
    if code not in (5, 6) or flag not in range(4):
        raise ValueError("Expected a variable gather")
    return (code - 5) ^ (flag // 2)
