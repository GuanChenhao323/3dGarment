"""Check two tolerance bands on independently movable seam lengths."""

from scipy.optimize import linprog


def conflict_type(x, y):
    if x[0] == y[0] == "gather":
        return "amount" if tuple(x[1]) == tuple(y[1]) else "direction"
    if x[0] == "gather":
        return "missed"
    if y[0] == "gather":
        return "extra"
    return "other"


def rows(o, key):
    if tuple(sorted((tuple(o[1]), tuple(o[2])))) != key:
        raise ValueError("Different seam")
    if o[0] == "seam_equal":
        lo = hi = 1.0
    elif o[0] in ("gather", "ease"):
        lo = 1 / (o[3] + int(o[0] == "ease"))
        hi = lo if o[0] == "gather" else 1.0
    else:
        raise ValueError("Unknown request")
    values = [(lo, -1.0), (-hi, 1.0)]
    return values if tuple(o[1]) == key[0] else [(b, a) for a, b in values]


def local_fit(key, intervals, requests, tol=3.0):
    if len(intervals) != 2 or not requests or tol < 0:
        raise ValueError("Invalid problem")
    a = [row for o in requests for row in rows(o, key)]
    result = linprog(
        [0.0, 0.0], A_ub=a, b_ub=[tol] * len(a), bounds=intervals, method="highs-ds"
    )
    if result.status not in (0, 2):
        raise RuntimeError(result.message)
    return result.success
