"""Shorten a single edge by moving a shared vertex with a two-circle linkage."""

from copy import deepcopy
from math import sqrt

import numpy as np
from guard_cut_geometry import failures

from sewable.core.geometry import Arc
from sewable.core.pattern import Pattern


def intersections(a, b, ra, rb):
    d = float(np.linalg.norm(b - a))
    if min(ra, rb, d) < 1e-8 or d > ra + rb + 1e-9 or d < abs(ra - rb) - 1e-9:
        return
    u = (b - a) / d
    x = (d * d + (ra - rb) * (ra + rb)) / (2 * d)
    h = sqrt(max(0.0, ra * ra - x * x))
    center = a + x * u
    offset = h * np.array([-u[1], u[0]])
    yield center + offset
    if h:
        yield center - offset


def transform(edge, anchor, old, new):
    """Orientation-preserving similarity about anchor. Return a uniform motion bound."""
    u = old - anchor
    v = new - anchor
    x, y = (u @ v) / (u @ u), (u[0] * v[1] - u[1] * v[0]) / (u @ u)
    linear = np.array([[x, -y], [y, x]])
    pts = np.asarray(edge.pts)
    moved = (pts - anchor) @ linear.T + anchor
    # For lines and Beziers the displacement is in the convex hull of control motions.
    bound = np.linalg.norm(moved - pts, axis=1).max()
    if isinstance(edge, Arc):
        scale = np.hypot(x, y)
        if edge.radius < edge.chord() / 2 + 1e-7:
            return float("inf")
        # Distance from the fixed endpoint cannot exceed the diameter.
        bound = 2 * edge.radius * np.hypot(x - 1, y)
        edge.radius *= scale
    edge.pts = list(moved)
    return float(bound)


def motions(panel, k, delta):
    want = panel.edges[k].length() - delta
    for vertex, fixed in (panel.endpoints[k], panel.endpoints[k][::-1]):
        other = [
            (i, t) for i, t in enumerate(panel.endpoints) if i != k and vertex in t
        ]
        if len(other) != 1:
            continue
        j, t = other[0]
        anchor = t[1] if t[0] == vertex else t[0]
        a, b, c = panel.vertices[[fixed, anchor, vertex]]
        r = panel.edges[k].chord() * want / (want + delta)
        for z in intersections(a, b, r, panel.edges[j].chord()):
            new = deepcopy(panel)
            bound = max(
                transform(new.edges[k], a, c, z), transform(new.edges[j], b, c, z)
            )
            if not bound <= 10 + 1e-8:
                continue
            new.vertices[vertex] = z
            new.sync_edges()
            if (
                abs(new.edges[k].length() - want) > 1e-6
                or abs(new.edges[j].length() - panel.edges[j].length()) > 1e-6
            ):
                continue
            yield bound, vertex, new


def shorten(p, target, partner):
    name, k = target
    delta = min(10.0, p.edge(target).length() * 0.05)
    step = {"ref": list(target), "delta": float(delta)}
    if name == partner[0]:
        return None, dict(step, status="same_panel")
    choices = sorted(motions(p.panels[name], k, delta), key=lambda x: x[:2])
    for motion, vertex, panel in choices:
        q = Pattern(p.name, {**p.panels, name: panel}, p.stitches)
        if not failures(q, {name}):
            return q, dict(
                step,
                status="ok",
                motion=motion,
                vertex=int(vertex),
                xy=panel.vertices[vertex].tolist(),
            )
    return None, dict(step, status="cut" if choices else "linkage")
