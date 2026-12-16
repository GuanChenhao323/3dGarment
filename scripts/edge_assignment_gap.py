"""How much extra geometric assignment cost does a complete set of seams require?"""

from collections import defaultdict
from functools import cache

import networkx as nx
import numpy as np
from match_witness import EPS, assign, total

from sewable.eval.metrics import _edge_samples, _geoms, chamfer_2d


def graph(names, links):
    g = nx.MultiGraph()
    g.add_nodes_from(names)
    used = set()
    for a, b in links:
        if a == b or a in used or b in used or a[0] not in g or b[0] not in g:
            raise ValueError("Not a set of distinct ports")
        used.update((a, b))
        g.add_edge(a[0], b[0])
    return g


def blocks(links, mapping):
    sets = defaultdict(list)
    for (u, i), (v, j) in links:
        a, b = mapping[u], mapping[v]
        if a > b:
            a, b, i, j = b, a, j, i
        sets[a, b].append((i, j))
    return sets


def block_assignment(c, gen, ref, mapping):
    # Maps are keyed by target panel. Edge rows are still generated edge indices.
    a = blocks(gen, mapping)
    b = blocks(ref, {k: k for k in c})
    if a.keys() != b.keys() or any(len(v) != len(b[k]) for k, v in a.items()):
        raise ValueError("Different panel multiplicities")
    picked = {k: [] for k in c}
    for (u, v), src in a.items():
        dst = b[u, v]

        def price(s, t, u=u, v=v):
            return float(c[u][s[0], t[0]] + c[v][s[1], t[1]])

        def reverse(s, t, loop=u == v, price=price):
            return loop and price(s, t[::-1]) < price(s, t)

        cost = np.array(
            [[price(s, t[::-1] if reverse(s, t) else t) for t in dst] for s in src]
        )
        for i, j in assign(cost):
            s, t = src[i], dst[j]
            if reverse(s, t):
                t = t[::-1]
            picked[u].append((s[0], t[0]))
            picked[v].append((s[1], t[1]))
    for k, d in c.items():
        ii, jj = zip(*picked[k], strict=True) if picked[k] else ((), ())
        nr, nc = d.shape
        if len(set(ii)) != len(ii) or len(set(jj)) != len(jj):
            raise ValueError("Reused endpoint")
        rows = sorted(set(range(nr)) - set(ii))
        cols = sorted(set(range(nc)) - set(jj))
        picked[k].extend((rows[i], cols[j]) for i, j in assign(d[np.ix_(rows, cols)]))
        if len(picked[k]) != min(d.shape):
            raise ValueError("Bad assignment size")
    return picked


def hits(picked, gen, ref, mapping):
    truth = {frozenset(s) for s in ref}
    lut = {(k, i): (k, j) for k, items in picked.items() for i, j in items}
    return sum(frozenset(lut.get((mapping[p], i)) for p, i in s) in truth for s in gen)


def measure(pn, gn, panel, edgemat, gen, ref, limit=20000):
    if len(pn) != len(gn) or len(gen) != len(ref) or not gen:
        raise ValueError("Need equal counts")
    left = graph(pn, gen)
    right = graph(gn, ref)
    base = assign(panel)
    best = total(panel, base)
    old = {pn[i]: gn[j] for i, j in base}
    c = {v: edgemat(u, v) for u, v in old.items()}
    matched = hits({k: assign(d) for k, d in c.items()}, gen, ref, old)
    original = int(
        {(k, len(v)) for k, v in blocks(gen, old).items()}
        == {(k, len(v)) for k, v in blocks(ref, {k: k for k in gn}).items()}
    )
    ix = {k: i for i, k in enumerate(gn)}

    def cost(m):
        return float(sum(panel[i, ix[m[k]]] for i, k in enumerate(pn)))

    options = []
    for m in nx.algorithms.isomorphism.MultiGraphMatcher(
        left, right
    ).isomorphisms_iter():
        if len(options) >= limit:
            return {"matched": matched, "original": original, "limited": 1}
        options.append((cost(m), m))
    if not options:
        raise ValueError("Isomorphism missing")
    lowest = min(v for v, m in options)
    panel_gap = lowest - best
    winner = None
    ties = 0
    # A tied witness must be independent of the hash order used by the matcher.
    for v, m in sorted(options, key=lambda item: tuple(ix[item[1][k]] for k in pn)):
        if v > lowest + EPS:
            continue
        ties += 1
        m = {x: m[x] for x in pn}
        c = {m[x]: edgemat(x, m[x]) for x in pn}
        chosen = block_assignment(c, gen, ref, m)
        if hits(chosen, gen, ref, m) != len(gen):
            raise ValueError("Incomplete witness")
        extra = sum(total(d, chosen[k]) - total(d, assign(d)) for k, d in c.items())
        if winner is None or extra < winner[0]:
            winner = (extra, m, chosen)
    gap, m, chosen = winner
    if min(panel_gap, gap) < -EPS or (original and panel_gap > EPS):
        raise ValueError("Inconsistent lower bound")
    return {
        "matched": matched,
        "original": original,
        "limited": 0,
        "permutations": len(options),
        "ties": ties,
        "panel_gap": panel_gap,
        "edge_gap": gap,
        "mapping": m,
        "edges": chosen,
    }


def inspect(p, gt):
    l, r = [_geoms(x, 2.0, "centroid") for x in (p, gt)]
    pn = [a.name for a in l]
    gn = [a.name for a in r]
    matrix = np.array([[chamfer_2d(a.samples, b.samples) for b in r] for a in l])
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite panel costs")
    left = {a.name: _edge_samples(p.panels[a.name], a.centroid) for a in l}
    right = {a.name: _edge_samples(gt.panels[a.name], a.centroid) for a in r}

    @cache
    def edges(u, v):
        return np.array([[chamfer_2d(a, b) for b in right[v]] for a in left[u]])

    def links(o):
        return [(tuple(s.a), tuple(s.b)) for s in o.stitches]

    return measure(pn, gn, matrix, edges, links(p), links(gt))
