"""Can one address satisfy both declarations within the endpoint length envelopes?"""

from compare_visible_repairs import pair
from seam_reach import length_interval, locked
from shared_lengths import slopes
from solve_local_seam_graph import vertices


def compatible(xbox, ybox, ops, tol=3.00001):
    """Eliminate y. Every lower affine function of x must lie below every upper."""
    left, right = xbox
    lows = [(0.0, ybox[0])]
    highs = [(0.0, ybox[1])]
    addr = pair(*ops[0][1:3])
    for op in ops:
        if pair(*op[1:3]) != addr:
            raise ValueError("Different addresses")
        lo, hi = slopes(op)
        if tuple(op[1]) == addr[0]:
            lows.append((lo, -tol))
            highs.append((hi, tol))
        else:
            lows.append((1 / hi, -tol / hi))
            highs.append((1 / lo, tol / lo))
    for a, b in lows:
        for c, d in highs:
            if a == c:
                if b > d:
                    return False
            elif a > c:
                right = min(right, (d - b) / (a - c))
            else:
                left = max(left, (d - b) / (a - c))
    return left <= right + 1e-8


def mismatch(a, b):
    if a[0] != b[0]:
        return "type"
    if a[0] == "seam_equal":
        return "same"
    if tuple(a[1]) != tuple(b[1]):
        return "direction"
    if a[3] != b[3]:
        return "amount"
    return "same"


def conflicts(p, reference, proposed):
    def aligned(ops):
        return {pair(*op[1:3]): op for op in ops}

    truth, guess = aligned(reference), aligned(proposed)
    if (
        not len(truth) == len(reference) == len(proposed)
        or truth.keys() != guess.keys()
    ):
        raise ValueError("Incomplete or duplicate requests")
    pins = locked(p)
    result = []
    for key in sorted(truth):
        a, b = truth[key], guess[key]
        label = mismatch(a, b)
        if label == "same":
            continue
        boxes = [
            length_interval(
                p.edge(k), *(0.0 if v in pins else 10.0 for v in vertices(p, k))
            )
            for k in key
        ]
        if (
            compatible(*boxes, [a])
            and compatible(*boxes, [b])
            and not compatible(*boxes, [a, b])
        ):
            result.append(
                {
                    "address": key,
                    "rule": label,
                    "truth": a,
                    "request": b,
                    "intervals": boxes,
                }
            )
    return result
