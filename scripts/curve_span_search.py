"""Choose two interior sewing breakpoints without changing a planar outline."""

from functools import lru_cache
from itertools import combinations, pairwise

import numpy as np
from learn_jacket_pairs import candidates, predict
from scipy.integrate import quad
from scipy.optimize import brentq

from sewable.core.geometry import Arc, CubicBezier, Line, QuadBezier
from sewable.core.pattern import Panel, Pattern, Stitch

MODES = ("uniform", "longest", "midpoint", "adaptive", "length")


def restrict(e, a, b):
    if not 0 <= a < b <= 1:
        raise ValueError("Interval outside curve")
    if a == 0 and b == 1:
        return e.copy()
    s, t = e.point(a), e.point(b)
    if isinstance(e, Line):
        return Line(s, t)
    if isinstance(e, Arc):
        _, radius, _, sweep = e._angles()
        major = abs(sweep * (b - a)) > np.pi
        return Arc(s, t, radius, major, "left" if (sweep > 0) != major else "right")
    if isinstance(e, QuadBezier):
        return QuadBezier(s, s + (b - a) * e.deriv(a) / 2, t)
    if isinstance(e, CubicBezier):
        return CubicBezier(
            s, s + (b - a) * e.deriv(a) / 3, t - (b - a) * e.deriv(b) / 3, t
        )
    raise ValueError("Unsupported edge")


def arc_length(e, t=1.0):
    if isinstance(e, (Arc, Line)):
        return e.length() * t
    return quad(lambda u: np.linalg.norm(e.deriv(u)), 0, t, epsabs=1e-9, epsrel=1e-10)[
        0
    ]


def parameter(e, f):
    if not 0 < f < 1:
        raise ValueError("Require an interior cut")
    if isinstance(e, (Arc, Line)):
        return float(f)
    d = f * arc_length(e)
    return float(brentq(lambda u: arc_length(e, u) - d, 0.0, 1.0))


def proposals(panel):
    edges = panel.edges
    length = np.array([arc_length(e) for e in edges])
    if not np.all(length > 0):
        raise ValueError("Degenerate source")
    prefix = np.r_[0.0, np.cumsum(length)]
    grid = [
        (i, parameter(e, f)) for i, e in enumerate(edges) for f in (0.25, 0.5, 0.75)
    ]
    mid = grid[1::3]
    longest = sorted(mid[i] for i in np.argsort(-length, kind="stable")[:2])
    for k in range(32):
        d = ((np.array([0.25, 0.75]) + k / 64) % 1) * prefix[-1]
        if np.abs(d[:, None] - prefix).min() > 1e-6:
            uniform = []
            for x in sorted(d):
                i = int(np.searchsorted(prefix, x) - 1)
                uniform.append((i, parameter(edges[i], (x - prefix[i]) / length[i])))
            break
    else:
        raise ValueError("No uniform phase")
    return {
        "uniform": [tuple(uniform)],
        "longest": [tuple(longest)],
        "midpoint": list(combinations(mid, 2)),
        "adaptive": list(combinations(grid, 2)),
    }


def spans(n, cuts):
    if (
        len(cuts) != 2
        or len(set(map(tuple, cuts))) != 2
        or any(not (0 <= i < n and 0 < t < 1) for i, t in cuts)
    ):
        raise ValueError("Expected two different interior cuts")
    return [
        (i, a, b)
        for i in range(n)
        for a, b in pairwise([0.0, *sorted(t for j, t in cuts if j == i), 1.0])
    ]


def materialize(p, r):
    h = r["hub"]
    panel = p.panels[h]
    if not panel.is_loop():
        raise ValueError("Expected contiguous cyclic indexing")
    parts = spans(len(panel.edges), r["cuts"])
    edges = [restrict(panel.edges[i], a, b) for i, a, b in parts]
    n = len(edges)
    q = p.copy()
    q.panels[h] = Panel(
        h,
        np.stack([e.start for e in edges]),
        [(i, (i + 1) % n) for i in range(n)],
        edges,
        roles=[panel.roles[i] for i, _, _ in parts],
        sa_mm=[panel.sa_mm[i] for i, _, _ in parts],
    )
    q.stitches = [Stitch(tuple(a), tuple(b)) for a, b in r["links"]]
    drift = max(
        float(np.linalg.norm(e.point(t) - panel.edges[i].point(a + (b - a) * t)))
        for e, (i, a, b) in zip(edges, parts, strict=True)
        for t in np.linspace(0, 1, 17)
    )
    if (
        drift > 1e-5
        or max(
            np.linalg.norm(e.end - edges[(j + 1) % n].start)
            for j, e in enumerate(edges)
        )
        > 1e-5
    ):
        raise ValueError("Curve restriction drift")
    return q, drift


@lru_cache(None)
def separated(n, k):
    return tuple(
        row
        for row in combinations(range(n), k)
        if all(b - a >= 2 for a, b in pairwise((*row, row[0] + n)))
    )


@lru_cache(None)
def layouts(n):
    return np.array(
        [s[i:] + s[:i] for s in separated(n, 4) for i in range(4)], dtype=int
    )


def costs(p, h, leaves, terms, model):
    # Reuse the frozen pair featurizer. Its normalization uses the original vertices.
    panel = p.panels[h].copy()
    panel.edges = [restrict(panel.edges[i], a, b) for i, a, b in terms]
    tables = []
    for leaf in leaves:
        other = p.panels[leaf]
        pairs, x = candidates(Pattern("feature_bank", {h: panel, leaf: other}, []))
        shape = (len(terms), len(other.edges))
        if pairs != [
            ((h, i), (leaf, j)) for i in range(shape[0]) for j in range(shape[1])
        ]:
            raise ValueError("Unexpected feature order")
        tables.append(np.stack([predict(x, model), -x[:, -1]]).reshape(2, *shape))
    return tables


def best_pairs(table):
    # For each ordered pair of hub spans, cache the best two eligible leaf edges.
    n = table.shape[1]
    choices = np.array([s for a, b in separated(n, 2) for s in ((a, b), (b, a))])
    vals = table[:, None, choices[:, 0]] + table[None, :, choices[:, 1]]
    return vals.max(axis=-1), choices[vals.argmax(axis=-1)]


def solve(p, model):
    if len(p.panels) != 3 or not all(v.is_loop() for v in p.panels.values()):
        raise ValueError("Expected three ordered loops")
    h = max(p.panels, key=lambda k: p.panels[k].bbox()[0])
    leaves = [k for k in p.panels if k != h]
    panel = p.panels[h]
    choices = proposals(panel)
    n = len(panel.edges)
    bank = list(
        dict.fromkeys(
            t for group in choices.values() for cuts in group for t in spans(n, cuts)
        )
    )
    ids = {t: i for i, t in enumerate(bank)}
    tables = costs(p, h, leaves, bank, model)
    caches = [[best_pairs(tab[k]) for tab in tables] for k in range(2)]
    plan = layouts(n + 2)
    results = {}
    for mode in MODES:
        group = choices["adaptive" if mode == "length" else mode]
        cache = caches[int(mode == "length")]
        ref = np.array([[ids[t] for t in spans(n, cuts)] for cuts in group])
        ix = ref[:, plan]
        score = (
            cache[0][0][ix[:, :, 0], ix[:, :, 1]]
            + cache[1][0][ix[:, :, 2], ix[:, :, 3]]
        )
        gi, ri = np.unravel_index(score.argmax(), score.shape)
        row = plan[ri]
        links = []
        for j, leaf in enumerate(leaves):
            u, v = row[2 * j : 2 * j + 2]
            a, b = cache[j][1][ref[gi, u], ref[gi, v]]
            links.extend([[[h, int(u)], [leaf, int(a)]], [[h, int(v)], [leaf, int(b)]]])
        item = {
            "hub": h,
            "cuts": [list(c) for c in group[gi]],
            "links": links,
            "objective": float(score[gi, ri]),
            "candidates": len(group),
        }
        materialize(p, item)
        results[mode] = item
    if (
        results["adaptive"]["objective"] + 1e-9 < results["midpoint"]["objective"]
        or results["midpoint"]["objective"] + 1e-9 < results["longest"]["objective"]
    ):
        raise ValueError("Nested search lost its incumbent")
    return results
