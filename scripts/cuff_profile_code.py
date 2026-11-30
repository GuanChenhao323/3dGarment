"""Quantize one authored inverse fullness for a known family of avatar wrist edits."""

import itertools

from test_cuff_wrist_memory import MIN_CHANGE


def width(z, profile, change=MIN_CHANGE):
    opening, wrist = profile
    return max(wrist, opening * z / change)


def advance(z, profiles, error):
    # Largest inverse fullness at distance <= error from z for every avatar.
    return min(MIN_CHANGE * (width(z, p) + error) / p[0] for p in profiles)


def cover(lo, hi, profiles, error, bins):
    cells = []
    for _ in range(bins):
        representative = min(hi, advance(lo, profiles, error))
        end = min(hi, advance(representative, profiles, error))
        cells.append((lo, representative, end))
        if end >= hi:
            break
        lo = end
    return cells


def partition(lo, hi, profiles, bits):
    """Greedily cover the interval by 2**bits feasible single-parameter cells."""
    if hi < lo or not profiles or any(min(p) <= 0 for p in profiles) or bits < 0:
        raise ValueError("Invalid cuff profile domain")
    low = 0.0
    high = max(width(hi, p) - width(lo, p) for p in profiles) + 1e-10
    for _ in range(55):
        mid = (low + high) / 2
        if cover(lo, hi, profiles, mid, 1 << bits)[-1][2] >= hi:
            high = mid
        else:
            low = mid
    cells = cover(lo, hi, profiles, high, 1 << bits)
    if cells[-1][2] < hi:
        raise ValueError("Uncovered cuff response")
    return cells, high


def codebook(lo, hi, profiles, bits, arm):
    if arm == "joint":
        return partition(lo, hi, profiles, bits)[0]
    if arm == "inverse":
        a, b = lo, hi
    elif arm == "ratio":
        a, b = 1 / hi, 1 / lo
    elif arm in ("response0", "response1"):
        prof = profiles[int(arm[-1])]
        a, b = width(lo, prof), width(hi, prof)
    else:
        raise ValueError("Unknown control")
    bounds = [lo, hi]
    if b - a > 1e-10:
        for k in range(1, 1 << bits):
            x = a + (b - a) * k / (1 << bits)
            if arm == "ratio":
                x = 1 / x
            elif arm.startswith("response"):
                x = MIN_CHANGE * x / prof[0]
            bounds.append(min(hi, max(lo, x)))
    ordered = sorted(set(bounds))
    # All baselines use the same minimax scalar decoder inside each cell.
    return [partition(x, y, profiles, 0)[0][0] for x, y in itertools.pairwise(ordered)]


def encode(z, cells):
    if not cells or not cells[0][0] - 1e-12 <= z <= cells[-1][2] + 1e-12:
        raise ValueError("History outside the registered encoding domain")
    return next(i for i, cell in enumerate(cells) if z <= cell[2] + 1e-13)
