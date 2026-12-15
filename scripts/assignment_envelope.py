"""Range of recovered joins over all minimum-Chamfer panel assignments."""

from collections import Counter
from functools import lru_cache

import numpy as np
from scipy.optimize import linear_sum_assignment

from sewable.eval.metrics import _geoms, chamfer_2d, match_edges

TOL = 1e-8


def assignments(cost, limit=100000):
    """Enumerate injections from the smaller side. Re-solve each remaining rectangle."""
    cost = np.asarray(cost, dtype=float)
    if cost.ndim != 2 or not np.isfinite(cost).all() or min(cost.shape) < 1:
        raise ValueError("Expected a finite nonempty matrix")
    transpose = cost.shape[0] > cost.shape[1]
    c = cost.T if transpose else cost
    m, n = c.shape

    @lru_cache(maxsize=20000)
    def lower(unused):
        i = n - len(unused)
        if i == m:
            return 0.0
        sub = c[i:, unused]
        return float(sub[linear_sum_assignment(sub)].sum())

    columns = tuple(range(n))
    bound = lower(columns) + TOL
    count = 0

    def walk(unused, total, links):
        nonlocal count
        i = len(links)
        if i == m:
            count += 1
            if count > limit:
                raise OverflowError("Incomplete enumeration")
            yield links
            return
        for j, k in enumerate(unused):
            rest = unused[:j] + unused[j + 1 :]
            value = total + c[i, k]
            if value + lower(rest) <= bound:
                edge = (k, i) if transpose else (i, k)
                yield from walk(rest, value, links + (edge,))

    yield from walk(columns, 0.0, ())


def envelope(q, g, observed):
    """The edge assignment within a given panel pair always uses the original metric."""
    a, b = (_geoms(x, 2.0, "centroid") for x in (q, g))
    cost = [[chamfer_2d(x.samples, y.samples) for y in b] for x in a]

    @lru_cache(None)
    def remap(i, j):
        p, t = a[i].name, b[j].name
        return {
            (p, u): (t, v) for u, v in match_edges(q.panels[p], g.panels[t]).items()
        }

    def pair(u, v):
        return tuple(sorted((tuple(u), tuple(v))))

    truth = Counter(pair(s.a, s.b) for s in g.stitches)
    counts = Counter()
    for links in assignments(cost):
        ids = {}
        for i, j in links:
            ids.update(remap(i, j))
        mapped = Counter(
            pair(ids[s.a], ids[s.b]) for s in q.stitches if s.a in ids and s.b in ids
        )
        counts[sum((truth & mapped).values())] += 1
    if observed not in counts:
        raise ValueError("The original score is absent from the optimal set")
    lo, hi = min(counts), max(counts)
    n, m = len(q.stitches), len(g.stitches)
    return {
        "choices": sum(counts.values()),
        "tied": int(sum(counts.values()) > 1),
        "changes": int(lo != hi),
        "low": lo,
        "high": hi,
        "matched": observed,
        "low_complete": int(n == m == lo),
        "high_complete": int(n == m == hi),
        "complete": int(n == m == observed),
        "same_count": int(n == m),
        "low_ppm": round(2e6 * lo / (n + m)),
        "high_ppm": round(2e6 * hi / (n + m)),
    }
