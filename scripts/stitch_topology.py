"""Exact structural keys for cyclic panels with at most one partner per boundary edge."""

from collections import Counter, defaultdict

import networkx as nx


def contour_key(sizes, seams, collapse=False):
    """Canonicalize successor and stitch involution on each connected component.

    A rooted traversal follows successor before partner, so the full transition
    table fixes an isomorphism. Only roots of the rarest invariant colour need
    inspection. No geometry, names, panel order, or curve types enter the key.
    """
    if not sizes or any(type(n) is not int or n < 1 for n in sizes.values()):
        raise ValueError("Bad panel sizes")
    mate = {}
    for a, b, flip in seams:
        if a == b or a in mate or b in mate:
            raise ValueError("Repeated seam endpoint")
        for p, i in (a, b):
            if p not in sizes or type(i) is not int or not 0 <= i < sizes[p]:
                raise ValueError("Bad reference")
        if flip not in (0, 1):
            raise ValueError("Invalid stitch orientation")
        mate[a] = (b, int(flip))
        mate[b] = (a, int(flip))
    succ = {}
    size = {}
    for p, n in sizes.items():
        ring = [(p, i) for i in range(n)]
        if collapse:
            ring = [
                v for i, v in enumerate(ring) if v in mate or ring[i - 1] in mate
            ] or ring[:1]
        size[p] = len(ring)
        succ.update(zip(ring, ring[1:] + ring[:1], strict=True))

    def colour(v):
        if v not in mate:
            return size[v[0]], -1, 0
        w, f = mate[v]
        return size[v[0]], f, size[w[0]]

    def rooted(first):
        ids = {first: 0}
        queue = [first]
        table = []
        for v in queue:
            nxt = succ[v]
            if nxt not in ids:
                ids[nxt] = len(ids)
                queue.append(nxt)
            if v in mate:
                side, flag = mate[v]
                if side not in ids:
                    ids[side] = len(ids)
                    queue.append(side)
                table.append((ids[nxt], ids[side], flag))
            else:
                table.append((ids[nxt], -1, -1))
        return tuple(table)

    parts = []
    unseen = set(succ)
    while unseen:
        start = unseen.pop()
        component = [start]
        choices = defaultdict(list)
        for v in component:
            choices[colour(v)].append(v)
            for w in (succ[v], mate.get(v, (v,))[0]):
                if w in unseen:
                    unseen.remove(w)
                    component.append(w)
        c = min(choices, key=lambda x: (len(choices[x]), x))
        parts.append(min(rooted(v) for v in choices[c]))
    return tuple(sorted(parts))


def structure(g):
    """Read SGSL before training. Refuse unsupported explicit boundary indexing."""
    if g["meta"].get("compact_mirror"):
        raise ValueError("Requires expanded panels")
    sizes = {}
    for p in g["panels"]:
        n = len(p["edges"])
        if p["name"] in sizes or len(p["verts"]) != n or "ep" in p:
            raise ValueError("Expected unique cyclic panel")
        sizes[p["name"]] = n
    return sizes, [(tuple(s[0]), tuple(s[1]), s[2]) for s in g["stitches"]]


def decoded(p):
    """Map decoded edge indices to one oriented contour per panel."""
    indices = {}
    sizes = {}
    for name, panel in p.panels.items():
        edges = panel.endpoints
        by_start = {a: i for i, (a, b) in enumerate(edges)}
        if not edges or len(by_start) != len(edges):
            raise ValueError("Invalid boundary")
        i = 0
        for j in range(len(edges)):
            if (name, i) in indices or edges[i][1] not in by_start:
                raise ValueError("Expected one closed boundary")
            indices[name, i] = (name, j)
            i = by_start[edges[i][1]]
        if i != 0:
            raise ValueError("Open boundary")
        sizes[name] = len(edges)
    return sizes, [(indices[s.a], indices[s.b], s.flip) for s in p.stitches]


class PanelGraphs:
    """Simple panel adjacency, with isolated panels and without self-seams or multiplicities."""

    def __init__(self):
        self.groups = defaultdict(list)
        self.n = 0

    def key(self, sizes, seams):
        g = nx.Graph()
        g.add_nodes_from(sizes)
        g.add_edges_from((a[0], b[0]) for a, b, _ in seams if a[0] != b[0])
        if len(g) != len(sizes):
            raise ValueError("Missing panel")
        invariant = tuple(
            sorted((d, tuple(sorted(g.degree(w) for w in g[v]))) for v, d in g.degree())
        )
        bucket = self.groups[invariant]
        for i, prev in bucket:
            if nx.is_isomorphic(g, prev):
                return i
        self.n += 1
        bucket.append((self.n, g))
        return self.n


class Inventory:
    """Index training designs by simple connectivity, free-run collapsed order and exact incidence."""

    def __init__(self):
        self.graphs = PanelGraphs()
        self.counts = [Counter() for _ in range(3)]

    def keys(self, data, *, prediction=False):
        sizes, seams = data
        connected = self.graphs.key(sizes, seams)
        if prediction and len({v for a, b, _ in seams for v in (a, b)}) != 2 * len(
            seams
        ):
            return connected, None, None
        return connected, contour_key(sizes, seams, True), contour_key(sizes, seams)

    def add(self, data):
        for c, k in zip(self.counts, self.keys(data), strict=True):
            c[k] += 1

    def seen(self, keys):
        flags = tuple(int(k in c) for k, c in zip(keys, self.counts, strict=True))
        if sorted(flags, reverse=True) != list(flags):
            raise ValueError("Inconsistent nesting")
        return flags
