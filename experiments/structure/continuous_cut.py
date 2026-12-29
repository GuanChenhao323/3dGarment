"""Keep the solved seam lengths while opening bad corners and separating crossing hulls."""

import itertools

import numpy as np
from scipy.optimize import minimize

from experiments.structure import cut_reflection as cut
from sewable.compile.geom import self_intersections
from sewable.core.geometry import Arc, decimate_min_spacing


def points(p):
    entries = list(p.vertices)
    spans = []
    locked = set()
    for (i, j), e in zip(p.endpoints, p.edges, strict=True):
        if isinstance(e, Arc):
            locked.update((i, j))
        k = len(entries)
        entries.extend(e.pts[1:-1])
        spans.append([i, *range(k, len(entries)), j])
    return np.array(entries), spans, locked


def rebuild(p, x, spans):
    q = p.copy()
    q.vertices[:] = x[: len(q.vertices)]
    for e, ids in zip(q.edges, spans, strict=True):
        e.pts = [x[i].copy() for i in ids]
    return q


def crossings(p):
    flat = [e.flatten(0.1)[:-1] for e in p.edges]
    original = np.vstack(flat)
    which = np.repeat(np.arange(len(flat)), list(map(len, flat)))
    outline = decimate_min_spacing(np.vstack((original, original[:1])), 1.0)[:-1]
    # Recover the retained sample indices in cyclic order, including repeated positions.
    ids = []
    j = 0
    for x in outline:
        while not np.array_equal(original[j], x):
            j += 1
        ids.append(int(which[j]))
        j += 1
    return sorted(
        {
            tuple(sorted((ids[i], ids[j])))
            for i, j, _ in self_intersections(outline, True)
        }
    )


def unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


def guards(p, spans):
    x = points(p)[0]
    rules = []
    for k, vertex, _ in cut.flags(p):
        if k == "self_intersection":
            continue
        if k != "spike":
            return []
        j = next(z for z, r in enumerate(spans) if r[0] == vertex)
        if any(isinstance(p.edges[i], Arc) for i in (j - 1, j)):
            return []
        a, b = spans[j - 1][-2], spans[j][1]
        bis = unit(unit(x[a] - x[vertex]) + unit(x[b] - x[vertex]))
        normal = np.array([-bis[1], bis[0]])
        for i, sign in ((a, 1), (b, -1)):
            rules.append(
                (i, vertex, sign * normal - np.tan(np.deg2rad(11)) * bis, 0.001)
            )
            rules.append((i, vertex, bis, 0.1))
    angles = np.arange(72) * np.pi / 36
    axes = np.stack((np.cos(angles), np.sin(angles)), 1)
    for i, j in crossings(p):
        if any(isinstance(p.edges[k], Arc) for k in (i, j)):
            return []
        a, b = spans[i], spans[j]
        if i == j:
            d = unit(x[a[-1]] - x[a[0]])
            rules.extend((s, t, d, 0.02) for t, s in itertools.pairwise(a))
            continue
        common = set(a) & set(b)
        if len(common) > 1:
            return []
        if common:
            (k,) = common
            pairs = [(u, k) for u in a if u != k] + [(k, v) for v in b if v != k]
        else:
            pairs = list(itertools.product(a, b))
        delta = np.asarray([x[u] - x[v] for u, v in pairs])
        axis = axes[np.argmax((delta @ axes.T).min(0))]
        rules.extend((u, v, axis, 0.05 if common else 0.2) for u, v in pairs)
    return rules


def equations(p, spans, keep, x, free):
    cost = []
    grad = []
    for j in keep:
        ids = spans[j]
        e = p.edges[j].copy()
        e.pts = [x[i] for i in ids]
        cost.append(e.length() - p.edges[j].length())
        g = np.zeros_like(x)
        g[ids] = np.asarray(e.length_grad()).reshape(-1, 2)
        grad.append(g[free].ravel())
    return np.asarray(cost), np.asarray(grad)


def linear(raw, x, free, rules):
    mats = []
    limits = []
    for a, b, d, s in rules:
        t = np.zeros_like(x)
        t[a] += d
        t[b] -= d
        mats.append(t[free].ravel())
        limits.append(s - d @ (x[a] - x[b]))
    # L1 distance is bounded exactly by four signed sums for each free point.
    for j in free:
        for v in itertools.product((-1.0, 1.0), repeat=2):
            d = np.array(v)
            t = np.zeros_like(x)
            t[j] = d
            mats.append(t[free].ravel())
            limits.append(-10.0 - d @ (x[j] - raw[j]))
    return np.stack(mats), np.asarray(limits)


def repair(raw, p, protected):
    x, spans, locked = points(p)
    src = points(raw)[0]
    free = sorted(set(range(len(x))) - locked)
    if not free:
        return None, "locked"
    keep = [i for i in sorted(protected) if any(j in free for j in spans[i])]

    def coords(v):
        y = x.copy()
        y[free] += v.reshape(-1, 2)
        return y

    def system(v):
        return equations(p, spans, keep, coords(v), free)

    eq = (
        [{"type": "eq", "fun": lambda v: system(v)[0], "jac": lambda v: system(v)[1]}]
        if keep
        else []
    )
    v = np.zeros(2 * len(free))
    rules = []
    q = p
    for attempt in range(3):
        add = guards(q, spans)
        if not add:
            return None, "unsupported"
        rules.extend(add)
        mat, rhs = linear(src, x, free, rules)
        box = {
            "type": "ineq",
            "fun": lambda z, A=mat, b=rhs: A @ z - b,
            "jac": lambda z, A=mat: A,
        }
        res = minimize(
            lambda z: 0.5 * z @ z,
            v,
            jac=lambda z: z,
            constraints=[*eq, box],
            method="SLSQP",
            options={"maxiter": 80, "ftol": 1e-10},
        )
        if not res.success or not np.isfinite(res.x).all():
            return None, "optimizer"
        v = res.x
        q = rebuild(p, coords(v), spans)
        if cut.hull(raw, q) > 10 + 1e-6 or any(
            abs(q.edges[i].length() - p.edges[i].length()) > 1e-6 for i in protected
        ):
            return None, "certificate"
        if not cut.flags(q):
            return q, "pass" + str(attempt + 1)
    return None, "still_invalid"
