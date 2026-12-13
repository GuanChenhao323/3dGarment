"""Pool target material across neighboring segments while preserving each side's total request."""

import math


def oriented_ratio(key, op):
    a, b = key
    ends = tuple(op[1]), tuple(op[2])
    if ends not in ((a, b), (b, a)):
        raise ValueError("Wrong edge")
    if op[0] == "seam_equal":
        return 1.0
    if op[0] != "gather" or not math.isfinite(op[3]) or op[3] < 1:
        raise ValueError("Expected equality or directed gathering")
    return op[3] if ends[0] == a else 1 / op[3]


def redistribute(block, ops, length):
    ratios = [oriented_ratio(k, ops[k]) for k in block]
    if len(block) < 2 or min(ratios) == max(ratios):
        return {k: ops[k] for k in block}
    weights = [length(a) + length(b) for a, b in block]
    if not all(math.isfinite(w) and w > 0 for w in weights):
        raise ValueError("Positive pair length required")
    left = math.fsum(w * r / (1 + r) for w, r in zip(weights, ratios, strict=True))
    right = math.fsum(w / (1 + r) for w, r in zip(weights, ratios, strict=True))
    if math.isclose(left, right, rel_tol=1e-12):
        return {(a, b): ["seam_equal", a, b] for a, b in block}
    if left > right:
        return {(a, b): ["gather", a, b, left / right] for a, b in block}
    return {(a, b): ["gather", b, a, right / left] for a, b in block}
