"""Intrinsic raw lengths and closest local chord updates on cyclic panels."""

import math

import numpy as np
from probe_mate_length import curve

from sewable.gen.stitch_program import expand


class ClosureError(RuntimeError):
    pass


def shared(a, b, code):
    if not (0 < min(a, b) and math.isfinite(a + b)):
        raise ValueError("Expected positive metric")
    if code == 0:
        diff = 0.0
    else:
        kind, side, x = code
        if side not in (0, 1) or not math.isfinite(x):
            raise ValueError("Bad ratio")
        sign = 1 - 2 * side
        if kind == "ease" and x >= 0:
            diff = sign * min(max(sign * math.log(a / b), 0.0), math.log1p(x))
        elif kind == "gather" and x >= 1:
            diff = sign * math.log(x)
        else:
            raise ValueError("Bad operation")
    mean = 0.5 * (math.log(a) + math.log(b))
    return math.exp(mean + 0.5 * diff), math.exp(mean - 0.5 * diff)


def targets(g, values, codes):
    if codes is not None:
        expand(g, codes)
    result = {}
    for i, ((s, t, _), v) in enumerate(zip(g["stitches"], values, strict=True)):
        a, b = v if codes is None else shared(*v, codes[i])
        for k, y in ((tuple(s), a), (tuple(t), b)):
            if k in result or not 0 < y < math.inf:
                raise ValueError("Invalid edge metric")
            result[k] = float(y)
    return result


def chords(v):
    return np.roll(v, -1, axis=0) - v


def metric(panel, target):
    a = np.asarray(panel["verts"], float)
    c = np.linalg.norm(chords(a), axis=1)
    active = np.array([(panel["name"], i) in target for i in range(len(a))])
    if np.min(c) <= 1e-8:
        raise ClosureError("zero_chord")
    d = c.copy()
    for j in np.flatnonzero(active):
        d[j] *= target[(panel["name"], int(j))] / curve(panel, int(j)).length()
    return a, d, active


def feasible(d):
    return bool(2 * d.max() < d.sum() - 1e-8)


def close(a, d, active):
    # A vertex belongs to both incident edges, including the closing edge.
    # Each iteration uses the minimum-norm solution of the linearized equations.
    i = np.flatnonzero(active)
    if not len(i):
        return a.copy()
    if active.all() and not feasible(d):
        raise ClosureError("polygon")
    j = (i + 1) % len(a)
    v = a.copy()
    for iteration in range(31):
        e = v[j] - v[i]
        n = np.linalg.norm(e, axis=1)
        err = d[i] - n
        if np.max(abs(err) / np.maximum(1, d[i])) < 1e-10:
            return v
        if iteration == 30 or n.min() < 1e-10:
            break
        unit = e / n[:, None]
        jac = np.zeros((len(i), len(a), 2))
        ids = np.arange(len(i))
        jac[ids, i] = -unit
        jac[ids, j] = unit
        m = jac.reshape(len(i), -1)
        delta = np.linalg.lstsq(m, err, rcond=1e-9)[0].reshape(-1, 2)
        for scale in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
            w = v + scale * delta
            q = d[i] - np.linalg.norm(w[j] - w[i], axis=1)
            if q @ q < err @ err:
                v = w
                break
        else:
            break
    raise ClosureError("iteration")


def carry(edge, src, dst):
    # Orientation-preserving similarity in the compact offset convention.
    denom = float(src @ src)
    if denom <= 1e-16 or dst @ dst <= 1e-16:
        raise ClosureError("zero_chord")
    if edge[0] == "line":
        return ["line"]
    x = (src @ dst) / denom
    y = (src[0] * dst[1] - src[1] * dst[0]) / denom
    if edge[0] == "arc":
        return ["arc", float(edge[1] * math.hypot(x, y))]
    if edge[0] not in ("quad", "cubic"):
        raise ValueError("Unsupported curve")
    mat = np.array([[x, -y], [y, x]])
    return [edge[0], *[(mat @ k).tolist() for k in edge[1:]]]


def render(g, target):
    parts = []
    motion = 0.0
    for p in g["panels"]:
        a, d, active = metric(p, target)
        if not active.any():
            parts.append(p)
            continue
        v = close(a, d, active)
        motion = max(motion, float(abs(v - a).sum(1).max()))
        edges = [
            carry(t, x, y)
            for t, x, y in zip(p["edges"], chords(a), chords(v), strict=True)
        ]
        panel = {**p, "verts": v.tolist(), "edges": edges}
        for j in np.flatnonzero(active):
            if not math.isclose(
                curve(panel, int(j)).length(),
                target[p["name"], int(j)],
                rel_tol=1e-7,
                abs_tol=1e-5,
            ):
                raise ClosureError("metric")
        parts.append(panel)
    return {**g, "panels": parts}, motion
