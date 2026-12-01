"""Two-body response codes for a shared calibration ruler."""

import math
from bisect import bisect_right

from cuff_profile_code import MIN_CHANGE, advance, width

RULERS = (0.5, 1.0, 2.0, 5.0, 10.0)


def observation_bins(lo, hi, p, step):
    low, high = (width(z, p) for z in (lo, hi))
    first, last = (math.floor(y / step + 0.5) for y in (low, high))
    return [
        (
            i,
            lo if i == first else max(lo, MIN_CHANGE * (i - 0.5) * step / p[0]),
            hi if i == last else min(hi, MIN_CHANGE * (i + 0.5) * step / p[0]),
        )
        for i in range(first, last + 1)
    ]


def loss(left, right, center, profiles):
    return max(
        abs(width(z, p) - width(center, p)) for z in (left, right) for p in profiles
    )


def rounded_code(bins, profiles, symbols):
    ends = [b for _, _, b in bins]

    def cover(error):
        index = 0
        groups = []
        while index < len(bins) and len(groups) < symbols:
            center = min(ends[-1], advance(bins[index][1], profiles, error))
            stop = bisect_right(ends, advance(center, profiles, error))
            if stop <= index:
                break
            groups.append((index, stop, center))
            index = stop
        return groups, index == len(bins)

    low, high = (
        0.0,
        max(width(ends[-1], p) - width(bins[0][1], p) for p in profiles) + 1e-7,
    )
    for _ in range(55):
        mid = (low + high) / 2
        if cover(mid)[1]:
            high = mid
        else:
            low = mid
    groups, complete = cover(high)
    if not complete:
        raise ValueError("Rounded ruler not covered")
    centers = [center for i, j, center in groups for _ in range(i, j)]
    return max(
        loss(a, b, m, profiles) for (_, a, b), m in zip(bins, centers, strict=True)
    ), centers


def ruler_plan(lo, hi, profiles, step, bits):
    choices = []
    for body, profile in enumerate(profiles):
        bins = observation_bins(lo, hi, profile, step)
        error, assigned = rounded_code(bins, profiles, 2**bits)
        alphabet = list(dict.fromkeys(assigned))
        symbols = {
            q: alphabet.index(value)
            for (q, _, _), value in zip(bins, assigned, strict=True)
        }
        choices.append((error, body, symbols, alphabet))
    return min(choices, key=lambda x: (x[0], x[1]))
