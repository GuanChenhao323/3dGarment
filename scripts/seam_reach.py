"""Necessary reachability tests for the frozen-endpoint local solver, in millimetres."""

import itertools
import math

from solve_local_seam_graph import vertices

from sewable.core.geometry import Arc, CubicBezier, Line, QuadBezier


def locked(pattern):
    return {
        key
        for name, panel in pattern.panels.items()
        for i, e in enumerate(panel.edges)
        if isinstance(e, Arc)
        for key in vertices(pattern, (name, i))
    }


def min_chord(delta, r):
    """Distance from delta to a radius-r L1 ball in the plane."""
    x, y = sorted(map(abs, delta), reverse=True)
    if x + y <= r:
        return 0.0
    if x - y >= r:
        return math.hypot(x - r, y)
    return (x + y - r) / math.sqrt(2)


def length_interval(edge, ra, rb):
    """Relax shared vertices. Controls remain fixed. Arc endpoints must be pinned."""
    if min(ra, rb) < 0:
        raise ValueError("Negative radius")
    if ra == rb == 0:
        return edge.length(), edge.length()
    d = edge.pts[-1] - edge.pts[0]
    if isinstance(edge, Line):
        r = ra + rb
        return min_chord(d, r), math.sqrt(float(d @ d) + 2 * r * max(abs(d)) + r * r)
    if not isinstance(edge, (QuadBezier, CubicBezier)):
        raise TypeError("Only fixed arcs supported")

    # The evaluator's positive quadrature sum of Euclidean speeds is convex in
    # the endpoints. A tangent minorizes it, a maximum occurs at a corner.
    def offsets(r):
        return [(r, 0), (-r, 0), (0, r), (0, -r)] if r else [(0.0, 0.0)]

    g = edge.length_grad()
    lo = max(
        min_chord(d, ra + rb),
        edge.length() - ra * max(abs(g[0])) - rb * max(abs(g[-1])),
        0.0,
    )
    trial = edge.copy()
    hi = 0.0
    for a, b in itertools.product(offsets(ra), offsets(rb)):
        trial.pts[0] = edge.pts[0] + a
        trial.pts[-1] = edge.pts[-1] + b
        hi = max(hi, trial.length())
    return lo, hi


def floor_error(op, first, second):
    """Optimistic directed error if two lengths are free anywhere in their intervals."""
    a, A = first
    b, B = second
    if op[0] == "gather":
        return max(0.0, a / op[3] - B, b - A / op[3])
    if op[0] == "ease":
        return max(0.0, a / (1 + op[3]) - B, b - A)
    if op[0] == "seam_equal":
        return max(0.0, a - B, b - A)
    raise ValueError("Unknown seam")


def bound(p, op, pinned, budget=10.0):
    intervals = []
    for ref in op[1:3]:
        r = [0.0 if k in pinned else budget for k in vertices(p, ref)]
        intervals.append(length_interval(p.edge(tuple(ref)), *r))
    return floor_error(op, *intervals)


def impossible(p, ops, budget=10.0):
    pins = locked(p)
    from repair_rectangular_panels import residual

    return {
        i
        for i, op in enumerate(ops)
        if residual(p, op) > 3 and bound(p, op, pins, budget) > 3.000001
    }
