"""Connected panel groups with retained original loops and external multiplicities."""

from collections import Counter
from itertools import chain

import networkx as nx


def graph(layout):
    sizes, links = layout
    g = nx.MultiGraph()
    g.add_nodes_from(sizes)
    g.add_edges_from((a[0], b[0]) for a, b, _ in links)
    if len(g) != len(sizes):
        raise ValueError("Unknown panel")
    return g


def check(small, large, parts):
    if len(parts) != len(small) or Counter(chain.from_iterable(parts)) != Counter(
        list(large)
    ):
        raise ValueError("Not a partition")
    mapped = {}
    for j, group in enumerate(parts):
        if not group or not nx.is_connected(large.subgraph(group)):
            raise ValueError("Disconnected group")
        mapped.update(dict.fromkeys(group, j))
    q = nx.MultiGraph()
    q.add_nodes_from(range(len(parts)))
    for a, b in large.edges():
        if a == b or mapped[a] != mapped[b]:
            q.add_edge(mapped[a], mapped[b])
    if not nx.is_isomorphic(q, small):
        raise ValueError("Contraction drift")


def search(small, large, limit=20000):
    if len(small) > len(large):
        raise ValueError("Size order")
    gap = len(large) - len(small)
    if nx.number_connected_components(small) != nx.number_connected_components(large):
        return "components", [], 0
    if nx.number_of_selfloops(small) != nx.number_of_selfloops(large):
        return "loops", [], 0
    target = small.number_of_edges()
    if large.number_of_edges() < target + gap:
        return "seams", [], 0
    nodes = sorted(large)
    ids = {n: i for i, n in enumerate(nodes)}
    edges = [(ids[a], ids[b]) for a, b in large.edges()]
    signature = sorted(d for _, d in small.degree())
    seen = set()

    def solve(part, count):
        if part in seen:
            return None
        if len(seen) >= limit:
            raise OverflowError("Partition limit")
        seen.add(part)
        cross = Counter()
        loops = Counter()
        for i, j in edges:
            u, v = part[i], part[j]
            if i == j:
                loops[u] += 1
            elif u != v:
                cross[min(u, v), max(u, v)] += 1
        remaining = sum(cross.values()) + sum(loops.values()) - target
        if remaining < count - len(small):
            return None
        if count == len(small):
            if remaining:
                return None
            groups = sorted(set(part))
            deg = {p: 2 * loops[p] for p in groups}
            for (a, b), m in cross.items():
                deg[a] += m
                deg[b] += m
            if sorted(deg.values()) != signature:
                return None
            q = nx.MultiGraph()
            q.add_nodes_from(groups)
            q.add_edges_from(cross.elements())
            q.add_edges_from((p, p) for p in loops.elements())
            if nx.is_isomorphic(small, q):
                return [
                    [n for n, j in zip(nodes, part, strict=True) if j == p]
                    for p in groups
                ]
            return None
        for (u, v), m in sorted(cross.items()):
            if remaining - m < count - len(small) - 1:
                continue
            w = solve(tuple(u if i == v else i for i in part), count - 1)
            if w is not None:
                return w
        return None

    try:
        found = solve(tuple(range(len(large))), len(large))
    except OverflowError:
        return "unresolved", [], len(seen)
    if found is None:
        return "search", [], len(seen)
    check(small, large, found)
    return "yes", found, len(seen)
