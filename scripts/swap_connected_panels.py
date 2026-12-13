"""Replace a connected set of panels without requiring consecutive serialized panels."""

from collections import defaultdict
from dataclasses import dataclass

import networkx as nx
from anonymous_pattern import CLOSE, END, FREE, LIMIT, MAX_LIVE, NEXT, OPEN
from connected_seam_cuts import divisions
from score_anonymous_beam import shape
from stitch_topology import contour_key


@dataclass
class Part:
    group: tuple
    inside: tuple
    outside: tuple
    ports: tuple
    sizes: tuple
    signature: tuple
    internal_key: tuple


def decode(t):
    p, edges = shape(t)
    ids = {k: i for i, k in enumerate(p)}
    return tuple(p.values()), tuple(
        ((ids[a], i), (ids[b], j), f) for (a, i), (b, j), f in edges
    )


def serialize(sizes, edges):
    slots = {}
    for j, (a, b, f) in enumerate(edges):
        for side, r in enumerate((a, b)):
            if r in slots or not 0 <= r[0] < len(sizes) or not 0 <= r[1] < sizes[r[0]]:
                raise ValueError("Invalid boundary")
            slots[r] = (j, side, f)
    seq = []
    live = []
    for p, n in enumerate(sizes):
        for i in range(n):
            v = slots.get((p, i))
            if v is None:
                seq.append(FREE)
                continue
            j, side, f = v
            if j in live:
                pos = live.index(j)
                seq.append(CLOSE + len(live) - pos - 1)
                live.pop(pos)
            else:
                if len(live) >= MAX_LIVE:
                    return None
                live.append(j)
                seq.append(OPEN + 2 * side + int(f))
        seq.append(NEXT)
    if live:
        raise ValueError("Unclosed ports")
    seq[-1] = END
    return seq if len(seq) <= LIMIT else None


def partitions(sizes, edges):
    g = nx.Graph()
    g.add_nodes_from(range(len(sizes)))
    g.add_edges_from((a[0], b[0]) for a, b, _ in edges)
    for group in nx.connected_components(g):
        if len(group) < len(sizes):
            yield group
        if len(group) < 2:
            continue
        address = [(p, i) for p in sorted(group) for i in range(sizes[p])]
        index = {v: i for i, v in enumerate(address)}
        mate = {}
        for a, b, f in edges:
            if a[0] in group:
                mate[a] = (index[b], f)
                mate[b] = (index[a], f)
        table = [
            (index[p, (i + 1) % sizes[p]], *mate.get((p, i), (-1, -1)))
            for p, i in address
        ]
        for u, v in divisions(table):
            blocked = {
                tuple(sorted((address[i][0], address[j][0])))
                for i, j in zip(u, v, strict=True)
            }
            a = {address[u[0]][0]}
            queue = list(a)
            for r in queue:
                for s in g[r]:
                    if s not in a and tuple(sorted((r, s))) not in blocked:
                        a.add(s)
                        queue.append(s)
            yield a
            yield group - a


def split(sizes, edges, group):
    internal = []
    external = []
    cut = []
    for a, b, f in edges:
        left, right = a[0] in group, b[0] in group
        if left and right:
            internal.append((a, b, f))
        elif not left and not right:
            external.append((a, b, f))
        elif left:
            cut.append((a, b, 0, f))
        else:
            cut.append((b, a, 1, f))
    cut.sort()
    panes = {}
    sig = tuple((panes.setdefault(p, len(panes)), f) for (p, _), _, _, f in cut)
    members = tuple(sorted(group))
    pos = {p: i for i, p in enumerate(members)}

    def local(x):
        return pos[x[0]], x[1]

    info = (
        tuple(sizes[p] for p in members),
        tuple(sorted((local(a), local(b), f) for a, b, f in internal)),
        tuple(local(a) for a, _, _, _ in cut),
    )
    return Part(members, tuple(internal), tuple(external), tuple(cut), sizes, sig, info)


def library(t):
    sizes, edges = decode(t)
    if serialize(sizes, edges) != t:
        raise ValueError("Not reversible")
    groups = defaultdict(list)
    for g in partitions(sizes, edges):
        z = split(sizes, edges, g)
        groups[z.signature].append(z)
    return groups


def substitute(x, y):
    if x.signature != y.signature:
        raise ValueError("Different interface")
    if x.internal_key == y.internal_key:
        return None
    order = [(0, p) for p in range(len(x.sizes)) if p not in x.group]
    if len(x.group) == len(y.group):
        selected = iter(y.group)
        order = [
            (1, next(selected)) if p in x.group else (0, p) for p in range(len(x.sizes))
        ]
    else:
        order[x.group[0] : x.group[0]] = [(1, p) for p in y.group]
    sizes = [(x, y)[s].sizes[p] for s, p in order]
    if sum(sizes) + len(sizes) > LIMIT:
        return None
    ids = {k: i for i, k in enumerate(order)}

    def where(side, ref):
        return ids[side, ref[0]], ref[1]

    edges = [
        (where(s, a), where(s, b), f)
        for s, pairs in enumerate((x.outside, y.inside))
        for a, b, f in pairs
    ]
    for (_, other, side, f), (new, _, _, _) in zip(x.ports, y.ports, strict=True):
        a, b = where(1, new), where(0, other)
        edges.append((b, a, f) if side else (a, b, f))
    if not edges:
        return None
    return tuple(sizes), edges


def proposals(ids, similarities, db, known, cap):
    from probe_opening_bits import canonical

    seen = set()
    skipped = set()
    for _, i, j in sorted(
        (-float(similarities[i]) - float(similarities[j]), i, j)
        for i in ids
        for j in ids
        if i != j
    ):
        for signature, hosts in db[i].items():
            for x in hosts:
                for y in db[j].get(signature, ()):
                    swap = substitute(x, y)
                    if swap is None:
                        continue
                    sizes, edges = swap
                    t = serialize(sizes, edges)
                    if t is None:
                        continue
                    code = tuple(canonical(t))
                    if code in known or code in skipped:
                        continue
                    skipped.add(code)
                    graph = contour_key(dict(enumerate(sizes)), edges)
                    if graph in seen:
                        continue
                    seen.add(graph)
                    if contour_key(*shape(t)) != graph:
                        raise ValueError("Changed wiring")
                    yield {
                        "actions": t,
                        "host": i,
                        "donor": j,
                        "remove": list(x.group),
                        "insert": list(y.group),
                        "width": len(x.ports),
                    }
                    if len(seen) >= cap:
                        return
