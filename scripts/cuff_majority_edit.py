"""Limit a model's cuff edit using a strict majority of measured width estimates."""

import math


def constrain_width(prediction, estimates, wrist, tolerance=3.0):
    if (
        len(estimates) != 8
        or tolerance <= 0
        or not all(math.isfinite(x) for x in (*estimates, wrist, prediction, tolerance))
    ):
        raise ValueError("Expected eight finite estimates and a positive tolerance")
    intervals = [(max(wrist, x - tolerance), x + tolerance) for x in estimates]
    # The extrema of the compatible set are endpoints of closed observation intervals.
    compatible = [
        v
        for interval in intervals
        for v in interval
        if sum(lo <= v <= hi for lo, hi in intervals) >= 5
    ]
    if not compatible:
        return prediction, None
    lo, hi = min(compatible), max(compatible)
    safe_lo, safe_hi = max(wrist, hi - tolerance), lo + tolerance
    if safe_lo > safe_hi + 1e-8:
        raise ValueError("Two strict majorities must share an observation interval")
    return max(safe_lo, min(prediction, safe_hi)), (lo, hi)
