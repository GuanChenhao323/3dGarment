"""Enumerate connected fibres of a surjection, assigning complete parts at once."""

import networkx as nx

from experiments.structure.panel_quotient import check


def adjacency(graph):
    return {a: {b: len(d) for b, d in graph[a].items() if b != a} for a in graph}


def solve(small, large, limit=500000):
    a, b = adjacency(small), adjacency(large)
    if (
        len(a) > len(b)
        or nx.number_connected_components(small)
        != nx.number_connected_components(large)
        or nx.number_of_selfloops(small) != nx.number_of_selfloops(large)
    ):
        return "no", [], 0
    loops = {i: large.number_of_edges(i, i) for i in b}
    wanted = {j: small.number_of_edges(j, j) for j in a}
    count = 0

    def allocate(free, unused, assigned):
        nonlocal count
        if not unused:
            return None if free else list(assigned.values())
        # Every partition contains exactly one group containing this pivot.
        root = max(
            sorted(free),
            key=lambda i: (
                sum(m for j, m in b[i].items() if j not in free),
                loops[i],
                len(b[i]),
            ),
        )
        max_size = len(free) - len(unused) + 1
        boundary = {
            i: tuple(sum(b[i].get(v, 0) for v in panel) for panel in assigned.values())
            for i in free
        }
        options = {
            j: (
                tuple(a[j].get(v, 0) for v in assigned),
                sum(m for v, m in a[j].items() if v in unused),
            )
            for j in unused
        }
        stack = [({root}, set(), set(b[root]) & free)]
        while stack:
            group, excluded, front = stack.pop()
            count += 1
            if count > limit:
                raise OverflowError("Partition limit")
            inside = sum(loops[i] for i in group)
            prev = tuple(map(sum, zip(*(boundary[i] for i in group), strict=True)))
            low = total = 0
            for p in group:
                for q, w in b[p].items():
                    if q in free and q not in group:
                        total += w
                        if q in excluded:
                            low += w
            possible = False
            for j in sorted(unused):
                back, forward = options[j]
                if (
                    inside > wanted[j]
                    or low > forward
                    or any(u > v for u, v in zip(prev, back, strict=True))
                ):
                    continue
                possible = True
                if inside == wanted[j] and total == forward and prev == back:
                    witness = allocate(
                        free - group, unused - {j}, {**assigned, j: sorted(group)}
                    )
                    if witness is not None:
                        return witness
            if not possible or len(group) >= max_size:
                continue
            # The first added frontier vertex fixes which earlier vertices must stay out.
            avoid = excluded.copy()
            for q in sorted(front):
                g = group | {q}
                stack.append(
                    (g, avoid.copy(), ((front | set(b[q])) & free) - g - avoid)
                )
                avoid.add(q)
        return None

    try:
        parts = allocate(set(b), set(a), {})
    except OverflowError:
        return "unresolved", [], count - 1
    if parts is None:
        return "no", [], count
    check(small, large, parts)
    return "yes", parts, count
