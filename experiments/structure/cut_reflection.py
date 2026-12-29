"""Finite alternatives to a failed cut. Each move preserves all edge lengths."""

from collections import Counter

import numpy as np

from sewable.check.config import CheckConfig
from sewable.check.report import Report
from sewable.check.t1_cut import check_t1
from sewable.core import Pattern
from sewable.gen.schema import Arc, _reflect_edge, reflect_points


def flags(p):
    r = Report("candidate")
    check_t1(Pattern("candidate", {p.name: p}, []), r, CheckConfig())
    return Counter(
        (z.check, z.ids.get("vertex"), z.ids.get("edge")) for z in r.failures("T1")
    )


def reflect(p, start, width):
    n = len(p.edges)
    if (
        not p.is_loop()
        or not 0 <= start < n
        or not 1 <= width < n
        or len({i for i, _ in p.endpoints}) != n
    ):
        raise ValueError("Expected a simple index cycle")
    ids = [(start + i) % n for i in range(width)]
    if any(isinstance(p.edges[i], Arc) for i in ids):
        return None
    a, b = p.vertices[p.endpoints[start][0]], p.vertices[p.endpoints[ids[-1]][1]]
    if np.linalg.norm(b - a) < 1e-7:
        return None
    q = p.copy()
    for i in ids:
        q.edges[i] = _reflect_edge(p.edges[i], a, b - a)
    for i in ids[1:]:
        j = p.endpoints[i][0]
        q.vertices[j] = reflect_points(p.vertices[j], a, b - a)
    q.sync_edges()
    if any(abs(q.edges[i].length() - p.edges[i].length()) > 1e-6 for i in ids):
        raise ValueError("Length drift")
    return q


def hull(p, q):
    """Sufficient pointwise motion bound for line and Bernstein curves."""
    if p.endpoints != q.endpoints:
        raise ValueError("Changed endpoints")
    cost = 0.0
    for e, f in zip(p.edges, q.edges, strict=True):
        if e.kind != f.kind:
            raise ValueError("Changed kind")
        if isinstance(e, Arc):
            if (
                e.radius != f.radius
                or e.large_arc != f.large_arc
                or e.center_side != f.center_side
                or not np.array_equal(e.pts, f.pts)
            ):
                return float("inf")
            continue
        cost = max(cost, float(np.abs(np.asarray(e.pts) - f.pts).sum(1).max()))
    return cost


def search(raw, p):
    if not flags(p):
        raise ValueError("Only failed cuts are eligible")
    candidates = []
    counts = Counter()
    for width in range(1, len(p.edges)):
        for start in range(len(p.edges)):
            q = reflect(p, start, width)
            if q is None:
                continue
            motion = hull(p, q)
            if motion < 1e-7:
                continue
            radius = hull(raw, q)
            counts["nontrivial"] += 1
            counts["inside"] += int(radius <= 10 + 1e-6)
            if flags(q):
                continue
            counts["valid"] += 1
            counts["in_budget"] += int(radius <= 10 + 1e-6)
            candidates.append((motion, width, start, radius))
    info = {k: counts[k] for k in ("nontrivial", "inside", "valid", "in_budget")}
    info["possible"] = int(bool(candidates))
    info["bounded"] = int(bool(counts["in_budget"]))
    info["single"] = int(any(w == 1 and r <= 10 + 1e-6 for _, w, _, r in candidates))
    info["candidates"] = [
        (m, w, j, r if np.isfinite(r) else None) for m, w, j, r in candidates
    ]
    return info


def choose(p, info, single):
    options = [
        (m, w, j, r)
        for m, w, j, r in info["candidates"]
        if r is not None and r <= 10 + 1e-6 and (not single or w == 1)
    ]
    if not options:
        return None
    best = min(options)
    _, w, j, _ = best
    return reflect(p, j, w), best
