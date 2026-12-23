"""Exact parent-compatible seam tests on the recorded lengths of two addressed curves."""

from fractions import Fraction


def number(a):
    return a if isinstance(a, Fraction) else Fraction(float(a))


def envelope(a, b):
    a, b = number(a), number(b)
    if min(a, b) <= 0:
        raise ValueError("Positive lengths required")
    inequalities = set()
    if abs(a - b) <= 3:
        inequalities.update(((1, -1), (-1, 1)))
    for swap, (u, v) in enumerate(((a, b), (b, a))):

        def add(x, y, swap=swap):
            inequalities.add((y, x) if swap else (x, y))

        upper = (v + 3) / u
        if v - u <= 3 and upper >= Fraction(2, 3):
            add(min(1, upper), -1)
            add(-1, 1)
        hi = min(Fraction(10, 11), upper)
        lo = max(0, (v - 3) / u)
        if lo <= hi:
            add(hi, -1)
            add(-lo, 1)
    if not inequalities:
        raise ValueError("No supported parent command")
    return sorted(inequalities)


def excess(rows, x, y):
    x, y = number(x), number(y)
    if not rows or min(x, y) <= 0:
        raise ValueError("Invalid edited seam")
    return max(0, max(u * x + v * y - 3 for u, v in rows))


def score(bands, lengths):
    return sum(excess(rows, *pair) for rows, pair in zip(bands, lengths, strict=True))


RULES = ("guard", "reader", "fallback", "motion", "robust", "reader_first", "protected")


def choose(g, r, source):
    def key(c, method):
        common = (c["cut"],)
        risk = c["risk"]
        motion = c["motion"]
        rc = c[source]
        if method == "fallback":
            order = (bool(c["bad"]),)
        elif method == "motion":
            order = (motion,)
        elif method == "robust":
            order = (risk, motion)
        elif method == "reader_first":
            order = (rc, motion)
        elif method == "protected":
            order = (not c["cert"], rc, risk, motion)
        else:
            raise ValueError(method)
        return common + order

    return {
        "guard": 0,
        "reader": 1,
        **{m: int(key(r, m) < key(g, m)) for m in RULES[2:]},
    }
