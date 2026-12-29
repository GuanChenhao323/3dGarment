"""Exact membership in small anonymous contact edit neighborhoods."""

import networkx as nx

ONE = ("missing", "extra", "pivot", "replace")
OUTCOMES = ("roster", "correct", "equal", *ONE, "multiple")


def variants(g):
    for u, v in g.edges():
        if u == v:
            continue
        h = g.copy()
        h.remove_edge(u, v)
        yield h, (u, v)


def shape(g):
    return tuple(sorted((d, int(g.has_edge(v, v))) for v, d in g.degree()))


def shared(g, h, ends, others):
    for a in ends:
        for b in others:
            if g.degree(a) != h.degree(b):
                continue
            g.nodes[a]["anchor"] = True
            h.nodes[b]["anchor"] = True
            try:
                if nx.is_isomorphic(
                    g, h, node_match=lambda x, y: x.get("anchor") == y.get("anchor")
                ):
                    return True
            finally:
                del g.nodes[a]["anchor"]
                del h.nodes[b]["anchor"]
    return False


def classify(a, b):
    if len(a) != len(b):
        return "roster"
    if nx.is_isomorphic(a, b):
        return "equal"
    if nx.number_of_selfloops(a) != nx.number_of_selfloops(b):
        return "multiple"
    diff = a.number_of_edges() - b.number_of_edges()
    if abs(diff) > 1:
        return "multiple"
    if diff:
        large, small = (a, b) if diff > 0 else (b, a)
        if any(
            shape(g) == shape(small) and nx.is_isomorphic(g, small)
            for g, _ in variants(large)
        ):
            return "extra" if diff > 0 else "missing"
        return "multiple"
    alternatives = {}
    for h, other in variants(b):
        alternatives.setdefault(shape(h), []).append((h, other))
    found = False
    for g, ends in variants(a):
        for h, other in alternatives.get(shape(g), []):
            if not nx.is_isomorphic(g, h):
                continue
            found = True
            if shared(g, h, ends, other):
                return "pivot"
    return "replace" if found else "multiple"


def stripped(g):
    h = g.copy()
    h.remove_edges_from(list(nx.selfloop_edges(h)))
    return h
