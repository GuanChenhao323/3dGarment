"""Recover the cuff limit from observable lengths when possible and query remaining uncertainty."""

import math

FLOOR = 50.0


def maximum_band(total, denominator, arm):
    if (
        any(not math.isfinite(x) or x <= 0 for x in (arm, denominator, total))
        or total <= FLOOR
    ):
        raise ValueError("Unsupported sleeve dimensions")
    return min(total - FLOOR, 0.7 * arm * total / denominator)


def feasible_band(reach, band, desired, denominator, arm):
    old = maximum_band(reach + band, denominator, arm)
    future = maximum_band(desired, denominator, arm)
    if band > old + 0.2:
        raise ValueError("Source does not follow the native cuff envelope")
    lower = min(band, future)
    return lower, lower if band < old - 0.2 else future


def specify(value, interval, bits):
    """Send an index into equal-width cells of a shared interval."""
    lower, upper = interval
    if not 0 <= bits <= 16 or not 0 < lower <= upper or not math.isfinite(value):
        raise ValueError("Invalid cuff interval or bit count")
    cells = 1 << bits
    if upper == lower:
        return 0, lower
    index = max(
        0, min(cells - 1, math.floor((value - lower) * cells / (upper - lower)))
    )
    return index, lower + (index + 0.5) * (upper - lower) / cells


def allocation_bits(interval):
    return max(0, (max(1, math.ceil((interval[1] - interval[0]) / 6)) - 1).bit_length())


def endpoint_messages(value, interval):
    """Compare a binary choice, an interval code and a prefix with an interior escape."""
    lo, hi = interval
    width = hi - lo
    bits = allocation_bits(interval)
    if width <= 6:
        for name in ("endpoint_only", "endpoint_escape", "endpoint_grid"):
            yield name, 0, 0, (lo + hi) / 2
        return
    upper = int(value - lo > hi - value)
    yield "endpoint_only", 1, upper, hi if upper else lo
    if value <= lo + 0.2:
        yield "endpoint_escape", 1, 0, lo
    elif value >= hi - 0.2:
        yield "endpoint_escape", 2, 2, hi
    else:
        symbol, height = specify(value, interval, bits)
        yield "endpoint_escape", bits + 2, (3 << bits) | symbol, height
    levels = (1 << bits) - 1
    symbol = max(0, min(levels, math.floor((value - lo) * levels / width + 0.5)))
    yield "endpoint_grid", bits, symbol, lo + symbol * width / levels
