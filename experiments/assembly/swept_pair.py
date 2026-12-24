"""First primitive contact under straight interpolation of two triangle updates."""

from itertools import product

import numpy as np
from sympy import QQ, Poly, Rational, Symbol

TIME = Symbol("t")
PRECISION = Rational(1, 10**20)
PAD = Rational(1, 10**6)


def cross(a, b):
    return tuple(a[i] * b[j] - a[j] * b[i] for i, j in ((1, 2), (2, 0), (0, 1)))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b, strict=True))


def path(a, b):
    v, w = Rational(float(a)), Rational(float(b))
    return Poly.from_list([w - v, v], TIME, domain=QQ)


def bounds(p, a, b):
    """Exact interval Horner evaluation."""
    lo = hi = 0
    for c in p.all_coeffs():
        products = (lo * a, lo * b, hi * a, hi * b)
        lo, hi = min(products) + c, max(products) + c
    return lo, hi


def candidates(points, one, two, kind):
    if kind == "vf":
        (u,) = one
        a, b, c = two
        e = sub(points[b], points[a])
        f = sub(points[c], points[a])
        r = sub(points[u], points[a])
    elif kind == "ee":
        a, b = one
        c, d = two
        e = sub(points[b], points[a])
        f = sub(points[c], points[d])
        r = sub(points[c], points[a])
    else:
        raise ValueError("Unknown contact")
    normal = cross(e, f)
    volume = dot(normal, r)
    if volume.is_zero:
        yield 0, 1, "coplanar"
        return
    roots = volume.intervals(eps=PRECISION, inf=0, sup=1)
    if not roots:
        return
    den = dot(normal, normal)
    s = dot(cross(r, f), normal)
    t = dot(cross(e, r), normal)
    inside = [s, t, den - s - t] if kind == "vf" else [s, t, den - s, den - t]
    for (lo, hi), multiplicity in roots:
        if lo < 0 or hi > 1:
            raise ValueError("Root outside update")
        if bounds(den, lo, hi)[0] <= 0:
            yield lo, hi, "degenerate"
            continue
        limits = [bounds(p, lo, hi) for p in inside]
        if any(y < 0 for _, y in limits):
            continue
        if any(x <= 0 for x, _ in limits):
            yield lo, hi, "boundary"
        elif multiplicity != 1 or lo == 0 or hi == 1:
            yield lo, hi, "grazing"
        else:
            yield lo, hi, kind


def queries():
    a, b = (0, 1, 2), (3, 4, 5)
    for u, v in ((a, b), (b, a)):
        for x in u:
            yield (x,), v, "vf"

    def edges(ring):
        return list(zip(ring, ring[1:] + ring[:1], strict=True))

    for x, y in product(edges(a), edges(b)):
        yield x, y, "ee"


def classify(start, end, intersect):
    states = np.asarray([start, end], dtype=float)
    if states.shape != (2, 6, 3) or not np.isfinite(states).all():
        raise ValueError("Need two positions of two disjoint triangles")
    if intersect(states[0]) or not intersect(states[1]):
        raise ValueError("Invalid crossing endpoints")
    points = [
        [path(a, b) for a, b in zip(x, y, strict=True)]
        for x, y in zip(*states, strict=True)
    ]
    events = []
    for one, two, kind in queries():
        a, b = states[:, one, :], states[:, two, :]
        if np.any(a.min((0, 1)) > b.max((0, 1))) or np.any(
            b.min((0, 1)) > a.max((0, 1))
        ):
            continue
        for lo, hi, label in candidates(points, one, two, kind):
            events.append((lo, hi, label, one, two))

    def ambiguous(reason):
        return {"type": "uncertain", "reason": reason}

    if not events:
        return ambiguous("no_root")
    events.sort()
    lo, hi, label, one, two = events[0]
    if label not in ("vf", "ee"):
        return ambiguous(label)
    limit = events[1][0] if len(events) > 1 else 1
    if hi >= limit:
        return ambiguous("tie")
    left = float(max(lo - PAD, lo / 2))
    right = float(min(hi + PAD, (limit + hi) / 2))

    def hits(t):
        return bool(intersect(states[0] + t * (states[1] - states[0])))

    if not left < float(lo) <= float(hi) < right or hits(left) or not hits(right):
        return ambiguous("bracket")
    return {
        "type": label,
        "time": float((lo + hi) / 2),
        "bounds": [str(lo), str(hi)],
        "a": list(one),
        "b": list(two),
        "bracket": [left, right],
    }
