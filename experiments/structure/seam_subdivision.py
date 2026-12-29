"""Compare cyclic panel plans after removing synchronized subdivisions."""

import networkx as nx


def merge_runs(plan):
    """Retain one paired address per maximal through-run, and all free slots.

    The chosen stitch is arbitrary inside a run. Members form a cyclic interval
    on each panel, so removing the others preserves the order on both sides.
    """
    sizes, seams = plan
    mate = {}
    links = nx.Graph()
    links.add_nodes_from(range(len(seams)))
    for k, (a, b, f) in enumerate(seams):
        for v, w in ((a, b), (b, a)):
            if (
                v in mate
                or v[0] not in sizes
                or not 0 <= v[1] < sizes[v[0]]
                or f not in (0, 1)
            ):
                raise ValueError("Invalid cyclic port")
            mate[v] = (w, f, k)
    for (p, i), ((q, j), f, k) in mate.items():
        if p == q:
            continue
        after = mate.get((p, (i + 1) % sizes[p]))
        other = (q, (j + (-1 if f else 1)) % sizes[q])
        if after and after[:2] == (other, f):
            links.add_edge(k, after[2])
    keep = sorted(min(c) for c in nx.connected_components(links))
    removed = {v for k in set(links) - set(keep) for v in seams[k][:2]}
    remap = {}
    counts = {}
    for p, n in sizes.items():
        ring = [(p, i) for i in range(n) if (p, i) not in removed]
        if not ring:
            raise ValueError("Removed an entire panel")
        counts[p] = len(ring)
        remap.update({v: (p, i) for i, v in enumerate(ring)})
    return counts, [(remap[a], remap[b], f) for k in keep for a, b, f in [seams[k]]]


def graph(plan, contacts=False):
    g = nx.Graph() if contacts else nx.MultiGraph()
    g.add_nodes_from(plan[0])
    g.add_edges_from((a[0], b[0]) for a, b, _ in plan[1])
    return g


def compare(a, b, key):
    ra, rb = merge_runs(a), merge_runs(b)
    contact = nx.is_isomorphic(graph(a, True), graph(b, True))
    multi = nx.is_isomorphic(graph(ra), graph(rb))
    signed = key(*ra, True) == key(*rb, True)
    if signed > multi or multi > contact:
        raise ValueError("Non-nested run checks")
    return {
        "contact": int(contact),
        "run_graph": int(multi),
        "signed_runs": int(signed),
        "pred_runs": len(ra[1]),
        "target_runs": len(rb[1]),
    }
