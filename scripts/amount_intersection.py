"""Isolated feasibility for one directed donor and multiple admissible ratios."""


def overlap(donor, receiver, ratios, tol=3.0):
    a, A = donor
    b, B = receiver
    if not (0 <= a <= A and 0 <= b <= B and tol >= 0 and ratios and min(ratios) > 0):
        raise ValueError("Invalid intervals")
    lo = 1 / max(ratios)
    hi = 1 / min(ratios)
    # max(b,hi*D-tol) <= min(B,lo*D+tol)
    lower = max(a, (b - tol) / lo)
    upper = min(A, (B + tol) / hi)
    if hi > lo:
        upper = min(upper, 2 * tol / (hi - lo))
    return lower <= upper + 1e-8
