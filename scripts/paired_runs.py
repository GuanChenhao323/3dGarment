"""Recognize synchronized subdivisions of a seam between two distinct panels."""

from collections import defaultdict

from stitch_topology import contour_key


def reduce_runs(graph):
    """Return contracted graph and original edge addresses per merged seam.

    Self seams are retained. Across distinct panels the successor on the first
    side must have the corresponding successor (or predecessor for a flip)
    as its partner. Transitive closure includes runs across boundary index zero.
    """
    sizes, seams = graph
    mate = {}
    for a, b, f in seams:
        if a in mate or b in mate or a == b or f not in (0, 1):
            raise ValueError("Invalid seam")
        for p, j in (a, b):
            if p not in sizes or not 0 <= j < sizes[p]:
                raise ValueError("Invalid endpoint")
        mate[a] = (b, int(f))
        mate[b] = (a, int(f))
    joined = set()
    for (p, i), ((q, j), f) in mate.items():
        if p == q:
            continue
        nxt = (p, (i + 1) % sizes[p])
        other = (q, (j + (-1 if f else 1)) % sizes[q])
        if mate.get(nxt) == (other, f):
            joined.add((p, i))
    renumber = {}
    reduced = {}
    for p, n in sizes.items():
        if n < 1:
            raise ValueError("Empty ring")
        start = next(((i + 1) % n for i in range(n) if (p, i) not in joined), 0)
        slot = 0
        for i in range(n):
            v = (p, (start + i) % n)
            renumber[v] = (p, slot)
            if v not in joined:
                slot += 1
        reduced[p] = max(1, slot)
    groups = defaultdict(list)
    for a, b, f in seams:
        lo, hi = sorted((renumber[a], renumber[b]))
        groups[lo, hi, int(f)].append(tuple(sorted((a, b))))
    if len({v for a, b, _ in groups for v in (a, b)}) != 2 * len(groups):
        raise ValueError("Non-bijective contraction")
    return (reduced, list(groups)), list(groups.values())


def descriptors(graph):
    simple, _ = reduce_runs(graph)
    return {
        "exact": contour_key(*graph),
        "free": contour_key(*graph, True),
        "paired": contour_key(*simple),
        "joint": contour_key(*simple, True),
    }


def mixing(groups, rules):
    if {k for g in groups for k in g} != set(rules):
        raise ValueError("Missing or extra declaration")
    multi = [g for g in groups if len(g) > 1]
    return {
        "blocks": len(multi),
        "inside": sum(map(len, multi)),
        "mixed_type": sum(len({rules[k][0] for k in g}) > 1 for g in multi),
        "mixed_rule": sum(len({rules[k] for k in g}) > 1 for g in multi),
    }
