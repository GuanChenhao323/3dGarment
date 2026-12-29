"""Release the endpoints of circular arcs while keeping a bound along the entire edge."""

import math

import numpy as np
from scipy.optimize import minimize

from experiments.structure import continuous_cut as old
from sewable.core.geometry import Arc, Line
from sewable.gen.schema import arc_from_sagitta


def angles(p):
    return np.array(
        [e._angles()[3] / 2 if isinstance(e, Arc) else 0.0 for e in p.edges]
    )


def samples(x, indices, u, n):
    """Evaluate z(t)=exp(i*(t-1)*u)*sin(t*u)/sin(u) in the chord frame."""
    a, b = indices.T
    d = x[b] - x[a]
    t = np.linspace(0.0, 1.0, n + 1)
    w = u[:, None]
    r = t * np.sinc(t * w / np.pi) / np.sinc(w / np.pi)
    theta = (t - 1) * w
    left = np.column_stack((-d[:, 1], d[:, 0]))
    return (
        x[a, None, :]
        + (r * np.cos(theta))[:, :, None] * d[:, None, :]
        + (r * np.sin(theta))[:, :, None] * left[:, None, :]
    )


def certificate(raw, p, n=256):
    if raw.endpoints != p.endpoints or any(
        e.kind != f.kind for e, f in zip(raw.edges, p.edges, strict=True)
    ):
        raise ValueError("Changed structure")
    ends = np.asarray(p.endpoints)
    a, b = angles(raw), angles(p)
    if (a * b < 0).any():
        raise ValueError("Inverted arc")
    delta = samples(raw.vertices, ends, a, n) - samples(p.vertices, ends, b, n)
    peak = np.abs(delta).sum(2).max(1)
    # Over the unit parameter interval the Euclidean acceleration is |2u|*length.
    acc = np.abs(a) * [e.length() for e in raw.edges] + np.abs(b) * [
        e.length() for e in p.edges
    ]
    return float(np.max(peak + math.sqrt(2) * acc / (4 * n * n)))


def build(p, x, u):
    q = p.copy()
    q.vertices[:] = x
    for j, (i, k) in enumerate(q.endpoints):
        s, t = x[i], x[k]
        if isinstance(p.edges[j], Arc):
            height = 0.5 * np.linalg.norm(t - s) * np.tan(0.5 * u[j])
            q.edges[j] = arc_from_sagitta(s, t, height)
            if not isinstance(q.edges[j], Arc):
                raise TypeError("Collapsed arc")
        elif isinstance(p.edges[j], Line):
            q.edges[j] = Line(s, t)
        else:
            raise TypeError("Unexpected curve")
    return q


def separators(points, whole):
    n, k, _ = points.shape
    m = k - 1
    ang = np.arange(72) * np.pi / 36
    axes = np.stack((np.cos(ang), np.sin(ang)), 1)
    size = m if whole else m // 4
    blocks = m // size
    pairs = set()
    for i, j, _ in old.self_intersections(points[:, :-1].reshape(-1, 2), True):
        pairs.add((i // size, j // size))
    rules = []
    for i, j in sorted(pairs):
        a, b = i // blocks, j // blocks
        if a == b:
            continue
        li, lj = i % blocks * size, j % blocks * size
        sa = np.arange(li, li + size + 1)
        sb = np.arange(lj, lj + size + 1)
        if (i + 1) % (blocks * n) == j:
            first = points[a, sa[-1]]
            vectors = np.vstack((points[a, sa[:-1]] - first, first - points[b, sb[1:]]))
            mode = 1
        elif (j + 1) % (blocks * n) == i:
            first = points[b, sb[-1]]
            vectors = np.vstack((points[a, sa[1:]] - first, first - points[b, sb[:-1]]))
            mode = -1
        else:
            vectors = (points[a, sa][:, None, :] - points[b, sb][None, :, :]).reshape(
                -1, 2
            )
            mode = 0
        axis = axes[np.argmax((vectors @ axes.T).min(0))]
        rules.append((a, b, sa, sb, mode, axis))
    return rules


def margins(pts, rules):
    output = []
    for a, b, sa, sb, mode, axis in rules:
        left = pts[a, sa] @ axis
        right = pts[b, sb] @ axis
        if mode == 1:
            output.extend(
                [left[:-1].min() - left[-1] - 0.01, right[0] - right[1:].max() - 0.01]
            )
        elif mode == -1:
            output.extend(
                [left[1:].min() - left[0] - 0.01, right[-1] - right[:-1].max() - 0.01]
            )
        else:
            output.append(left.min() - right.max() - 0.2)
    return output


def directions(x, ends, u):
    d = x[ends[:, 1]] - x[ends[:, 0]]
    theta = np.arctan2(d[:, 1], d[:, 0])
    alpha = theta - u
    beta = np.roll(theta + u, 1) + np.pi
    return np.stack((np.cos(alpha), np.sin(alpha)), 1), np.stack(
        (np.cos(beta), np.sin(beta)), 1
    )


def attempt(raw, p, sewn, flex, whole):
    ends = np.asarray(p.endpoints)
    u0 = angles(p)
    arcs = np.flatnonzero(u0)
    chosen = arcs if flex else np.array([], dtype=int)
    ids = sorted(sewn if flex else set(sewn) | set(arcs))
    sizes = np.array([e.length() for e in p.edges])
    span = np.linalg.norm(p.vertices[ends[:, 1]] - p.vertices[ends[:, 0]], axis=1)
    scale = np.maximum(1.0, span[chosen] * 0.25)
    z0 = np.zeros(p.vertices.size + len(chosen))
    bounds = [(-20.0, 20.0)] * p.vertices.size
    for j, v in zip(chosen, scale, strict=True):
        lo, hi = sorted([math.copysign(t, u0[j]) for t in (1e-4, np.pi - 1e-4)])
        bounds.append(((lo - u0[j]) * v, (hi - u0[j]) * v))

    def decode(z):
        x = p.vertices + z[: p.vertices.size].reshape(-1, 2)
        u = u0.copy()
        u[chosen] += z[p.vertices.size :] / scale
        return x, u

    def lengths(z):
        x, u = decode(z)
        new = np.linalg.norm(x[ends[:, 1]] - x[ends[:, 0]], axis=1)
        return (
            new
            - np.where(
                np.isin(np.arange(len(ends)), list(sewn)),
                sizes * np.sinc(u / np.pi),
                span,
            )
        )[ids]

    pts = samples(p.vertices, ends, u0, 16)
    start = samples(raw.vertices, ends, angles(raw), 16)
    guards = separators(pts, whole)
    out, inc = directions(p.vertices, ends, u0)
    spikes = [
        next(i for i, (a, _) in enumerate(p.endpoints) if a == vertex)
        for name, vertex, _ in old.cut.flags(p)
        if name == "spike"
    ]
    if not spikes and not guards:
        return None, "no_guard"
    axes = {j: old.unit(inc[j] + out[j]) for j in spikes}

    def valid(z):
        x, u = decode(z)
        y = samples(x, ends, u, 16)
        tests = margins(y, guards)
        o, h = directions(x, ends, u)
        for j, axis in axes.items():
            left = np.array([-axis[1], axis[0]])
            tests.extend(
                (
                    h[j] @ left - np.sin(np.deg2rad(11)),
                    -o[j] @ left - np.sin(np.deg2rad(11)),
                    o[j] @ axis,
                    h[j] @ axis,
                )
            )
        tests.extend(9.95 - np.abs(y - start).sum(2).max(1))
        return np.array(tests)

    def objective(z):
        x, u = decode(z)
        return np.square(samples(x, ends, u, 16) - pts).sum() / 17

    cons = [{"type": "ineq", "fun": valid}]
    if ids:
        cons.append({"type": "eq", "fun": lengths})
    r = minimize(
        objective,
        z0,
        bounds=bounds,
        constraints=cons,
        method="SLSQP",
        options={"ftol": 1e-10, "maxiter": 90},
    )
    if not r.success or not np.isfinite(r.x).all():
        return None, "optimizer"
    try:
        q = build(p, *decode(r.x))
    except (TypeError, ValueError):
        return None, "degenerate"
    if any(abs(q.edges[j].length() - sizes[j]) > 1e-6 for j in ids):
        return None, "length"
    if not flex and np.max(abs(angles(q) - u0)) > 1e-7:
        return None, "sweep"
    if certificate(raw, q) > 10.0:
        return None, "motion"
    if old.cut.flags(q):
        return None, "cut"
    return q, "whole" if whole else "quarter"


def repair(raw, p, sewn, flex):
    if old.points(p)[2] != set(range(len(p.vertices))) or any(
        not isinstance(e, (Arc, Line)) for e in p.edges
    ):
        raise ValueError("Expected a fully locked panel")
    results = []
    for whole in (True, False):
        q, reason = attempt(raw, p, sewn, flex, whole)
        results.append(reason)
        if q is not None:
            return q, results
    return None, results
