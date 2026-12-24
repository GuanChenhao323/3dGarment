"""Insert predicted knots without approximating or moving an existing corner."""

from collections import Counter
from itertools import pairwise

import numpy as np
from scipy.optimize import linear_sum_assignment

from experiments.structure import free_run_fit as fit
from sewable.core.geometry import CubicBezier


def additions(original, donor, mode):
    if len(donor) <= len(original) or min(original) <= 1e-6 or min(donor) <= 1e-6:
        return []
    old = np.r_[0.0, np.cumsum(original) / sum(original)]
    if mode == "longest":
        z = list(old)
        add = []
        for _ in range(len(donor) - len(original)):
            i = int(np.argmax(np.diff(z)))
            u = (z[i] + z[i + 1]) / 2
            z.insert(i + 1, u)
            add.append(u)
        return sorted(add)
    w = np.ones(len(donor)) if mode == "uniform" else donor
    proposed = (np.cumsum(w) / sum(w))[:-1]
    _, occupied = linear_sum_assignment(np.abs(old[1:-1, None] - proposed[None, :]))
    return list(np.delete(proposed, occupied))


def elevate(edge):
    c = np.array(edge.pts)
    while len(c) < 4:
        a = np.arange(1, len(c))[:, None] / len(c)
        c = np.vstack((c[0], a * c[:-1] + (1 - a) * c[1:], c[-1]))
    return c


def split(c, t):
    if not 0 < t < 1:
        raise ValueError("Endpoint cut")
    left = [c[0]]
    right = [c[-1]]
    while len(c) > 1:
        c = (1 - t) * c[:-1] + t * c[1:]
        left.append(c[0])
        right.append(c[-1])
    return np.array(left), np.array(right[::-1])


def subdivide(edge, solved, ts):
    if edge.kind == "arc":
        return None
    vertices = fit.alg.polyline(edge)
    dist = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(vertices, axis=0), axis=1))]
    params = np.interp(np.asarray(ts) * dist[-1], dist, np.linspace(0, 1, len(dist)))
    if min(np.diff(np.r_[0, params, 1.0])) < 1e-6:
        return None
    remaining = elevate(edge)
    parts = []
    last = 0.0
    for t in params:
        first, remaining = split(remaining, (t - last) / (1 - last))
        parts.append(CubicBezier(*first))
        last = t
    parts.append(CubicBezier(*remaining))
    if min(e.chord() for e in parts) < 1e-3:
        return None
    result = [z.copy() for z in parts]
    result[0].pts[0] = solved.start.copy()
    result[-1].pts[-1] = solved.end.copy()
    ts = np.linspace(0, 1, 513)
    peak = max(
        float(np.linalg.norm(fit.sample([a], ts) - fit.sample(b, ts), axis=1).max())
        for a, b in ((edge, parts), (solved, result))
    )
    if peak > 3 or not np.isfinite(peak):
        return None
    return [np.asarray(x.pts).tolist() for x in parts], peak


def propose(p, q, name, ids, w, mode):
    lengths = [float(p.panels[name].edges[i].length()) for i in ids]
    cuts = additions(lengths, w, mode)
    if not cuts:
        return None
    bounds = np.r_[0, np.cumsum(lengths) / sum(lengths)]
    out = []
    peak = 0.0
    for i, (a, b) in zip(ids, pairwise(bounds), strict=True):
        ts = [(u - a) / (b - a) for u in cuts if a < u < b]
        if not ts:
            continue
        z = subdivide(p.panels[name].edges[i], q.panels[name].edges[i], ts)
        if z is None:
            return None
        points, cost = z
        peak = max(peak, cost)
        out.append([name, [i], points])
    if sum(len(v) - 1 for _, _, v in out) != len(w) - len(ids):
        return None
    return out, peak


def predict(p, q, items, mode):
    skips = Counter()
    patches = []
    peak = 0.0
    n = 0
    for name, ids, w in items:
        if len(ids) >= len(w):
            skips["merge"] += 1
            continue
        v = propose(p, q, name, ids, w, mode)
        if v is None:
            skips["guard"] += 1
            continue
        patches.extend(v[0])
        peak = max(peak, v[1])
        n += 1
    if patches:
        a, b = fit.rebuild(p, patches), fit.rebuild(q, patches)
        if fit.displacement(a, b) > 10.00001:
            raise ValueError("Budget")
        if any(fit.failures(z) for z in (p, q, a, b)):
            skips["unsafe"] = n
            n = 0
            patches = []
    return {
        "patches": patches,
        "accepted": n,
        "skips": dict(skips),
        "peak_um": round(peak * 1000),
        "added": sum(len(v) - 1 for _, _, v in patches),
    }
