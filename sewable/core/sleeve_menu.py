"""One unilateral source byte for a shared menu of later gather reductions."""

from bisect import bisect_left
from math import isfinite

from .sleeve_record import maxima


def menu_edges(upper, decrements):
    """Keep every interior decision threshold as an exact right-inclusive boundary."""
    if not isfinite(upper) or upper <= 1:
        raise ValueError("Invalid upper fullness")
    thresholds = {1.0, upper}
    for d in decrements:
        if not isfinite(d) or d < 0:
            raise ValueError("Invalid reduction")
        thresholds.add(min(upper, 1.0 + d))
    cuts = sorted(thresholds)
    intervals = list(zip(cuts[:-1], cuts[1:], strict=True))
    if len(intervals) > 95:
        raise ValueError(
            "One unilateral byte cannot give each decision interval a level"
        )
    counts = [1] * len(intervals)
    for _ in range(95 - len(intervals)):
        i = max(
            range(len(intervals)),
            key=lambda j: (intervals[j][1] - intervals[j][0]) / counts[j],
        )
        counts[i] += 1
    edges = [1.0]
    for (lo, hi), count in zip(intervals, counts, strict=True):
        edges.extend(lo + (hi - lo) * i / count for i in range(1, count))
        edges.append(hi)
    if any(not a < (a + b) / 2 < b for a, b in zip(edges[:-1], edges[1:], strict=True)):
        raise ValueError(
            "Decision cells are too narrow for distinct floating-point midpoints"
        )
    return edges


def pack_menu_unilateral(mask, amounts, bounds, decrements):
    highs = maxima(bounds)
    if mask not in ("10", "01") or len(amounts) != 2:
        raise ValueError("Expected one active sleeve")
    side = mask.index("1")
    q = amounts[side]
    if not 1.0 < q <= highs[side] or amounts[1 - side] != 1.0:
        raise ValueError("Invalid unilateral source")
    edges = menu_edges(highs[side], decrements)
    cell = bisect_left(edges, q) - 1
    return bytes([1 + 95 * side + cell])


def unpack_menu_unilateral(packet, bounds, decrements):
    highs = maxima(bounds)
    if len(packet) != 1 or not 1 <= packet[0] <= 190:
        raise ValueError("Expected one unilateral menu byte")
    side, cell = divmod(packet[0] - 1, 95)
    edges = menu_edges(highs[side], decrements)
    q = (edges[cell] + edges[cell + 1]) / 2
    return (q, 1.0) if side == 0 else (1.0, q)
