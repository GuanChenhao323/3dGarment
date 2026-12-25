"""Cut connected panel groups and transfer their attachments in cyclic order."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import accumulate, combinations, permutations, product

from anonymous_pattern import END, LIMIT, NEXT
from seam_fragments import encode, join
from stitch_topology import contour_key


def actions(parts):
    tokens = [x for row in parts for x in (*row[1:], NEXT)]
    tokens[-1] = END
    return tokens


def layout(parts):
    sizes, links = join(parts)
    return tuple(sizes), tuple(links)


def incidence(data):
    sizes, links = data
    endpoints = [(p, e) for p, n in enumerate(sizes) for e in range(n)]
    return dict(enumerate(sizes)), [
        (endpoints[u], endpoints[v], f) for u, v, f in links
    ]


@lru_cache(maxsize=8192)
def identity(data):
    return contour_key(*incidence(data))


def cuts(adj):
    """All guest subsets with a connected interior and one or two external neighbors."""
    nodes = set(range(len(adj)))
    for k in (1, 2):
        for a in combinations(range(len(adj)), k):
            anchors = set(a)
            remaining = nodes - anchors
            while remaining:
                stack = [min(remaining)]
                remaining.remove(stack[0])
                seen = set(stack)
                boundary = set()
                for i in stack:
                    boundary.update(adj[i] & anchors)
                    extra = adj[i] & remaining
                    remaining.difference_update(extra)
                    stack.extend(extra)
                    seen.update(extra)
                if boundary == anchors and 2 <= len(seen) <= len(nodes) - 2:
                    yield a, tuple(sorted(seen))


@dataclass(frozen=True)
class Half:
    sizes: tuple
    links: tuple
    rings: tuple


def halve(data, anchors, block):
    sizes, links = data
    active = set(block)
    side = [int(i in active) for i in range(len(sizes)) for _ in range(sizes[i])]
    local = [{}, {}]
    for i, k in enumerate(side):
        local[k][i] = len(local[k])
    spans = tuple(accumulate((0, *sizes)))
    labels = {
        v: k for k, p in enumerate(anchors) for v in range(spans[p], spans[p + 1])
    }
    internal = [[], []]
    rings = [[] for _ in anchors]
    for a, b, f in links:
        s = side[a]
        if s == side[b]:
            internal[s].append((local[s][a], local[s][b], f))
        else:
            u, v = (b, a) if s else (a, b)
            rings[labels[u]].append((u, local[0][u], local[1][v], f))
    if not all(rings):
        raise ValueError("Absent anchor")
    return tuple(
        Half(
            tuple(n for i, n in enumerate(sizes) if int(i in active) == k),
            tuple(internal[k]),
            tuple(tuple((t[1 + k], t[3]) for t in sorted(r)) for r in rings),
        )
        for k in (0, 1)
    )


def signature(half):
    def cycle(ring):
        seq = tuple(f for _, f in ring)
        return min(seq[i:] + seq[:i] for i in range(len(seq)))

    return tuple(sorted(cycle(r) for r in half.rings))


@lru_cache(maxsize=384)
def split_graph(parts):
    data = layout(parts)
    sizes, links = incidence(data)
    adj = [set() for _ in sizes]
    for (p, _), (q, _), _ in links:
        if p != q:
            adj[p].add(q)
            adj[q].add(p)
    lib = defaultdict(list)
    for a, b in cuts(adj):
        left, right = halve(data, a, b)
        lib[signature(left)].append((b, left, right))
    return dict(lib)


def glue(host, guest):
    if len(host.rings) != len(guest.rings):
        return
    offset = sum(host.sizes)
    links = list(host.links) + [(offset + u, offset + v, f) for u, v, f in guest.links]
    for perm in permutations(range(len(host.rings))):
        options = []
        for src, k in zip(host.rings, perm, strict=True):
            dst = guest.rings[k]
            choices = []
            if len(src) == len(dst):
                for shift in range(len(src)):
                    r = dst[shift:] + dst[:shift]
                    if all(a[1] == b[1] for a, b in zip(src, r, strict=True)):
                        choices.append(
                            (
                                shift,
                                [
                                    (u, v + offset, f)
                                    for (u, f), (v, _) in zip(src, r, strict=True)
                                ],
                            )
                        )
            options.append(choices)
        for choices in product(*options):
            cross = [e for _, piece in choices for e in piece]
            yield (
                (host.sizes + guest.sizes, tuple(sorted(links + cross))),
                [perm, tuple(i for i, _ in choices)],
            )


def connected(a, b, limit):
    lib = split_graph(b)
    for key, items in sorted(split_graph(a).items(), key=lambda q: (len(q[0]), q[0])):
        if len(key) > limit:
            break
        for h, left, _ in items:
            for g, _, right in lib.get(key, ()):
                for data, order in glue(left, right):
                    yield data, [h, g, *order]


def serial(a, b):
    for i in range(2, len(a) - 1):
        for j in range(2, len(b) - 1):
            if a[i][0] != b[j][0]:
                continue
            for k, t in enumerate((a[:i] + b[j:], b[:j] + a[i:])):
                if len(t) > 40 or sum(map(len, t)) > LIMIT:
                    yield None, [i, j, k]
                elif any(any(v >= 5 for v in piece[1:]) for piece in t):
                    yield layout(t), [i, j, k]


def proposals(host, donors, mode, budget=64, cap=4096):
    if mode not in ("one", "two", "serial"):
        raise ValueError("Wrong replacement family")
    active = []
    streams = set()
    for rank, (i, parts) in enumerate(donors, 1):
        if parts in streams:
            continue
        streams.add(parts)
        seq = (
            serial(host, parts)
            if mode == "serial"
            else connected(host, parts, 1 if mode == "one" else 2)
        )
        active.append((i, rank, seq))
    seen = {identity(layout(host))}
    items = []
    trials = invalid = 0
    while active and len(items) < budget and trials < cap:
        more = []
        for i, rank, it in active:
            result = next(it, None)
            if result is None:
                continue
            more.append((i, rank, it))
            trials += 1
            data, edit = result
            if data is None or len(data[0]) > 40 or sum(data[0]) + len(data[0]) > LIMIT:
                invalid += 1
            elif (key := identity(data)) not in seen:
                try:
                    output = encode(*data)
                except ValueError as exc:
                    if str(exc) != "Too many open seams":
                        raise
                    invalid += 1
                else:
                    if layout(output) != data:
                        raise ValueError("Invalid stream")
                    seen.add(key)
                    items.append(
                        {
                            "donor": i,
                            "position": rank,
                            "edit": edit,
                            "actions": actions(output),
                        }
                    )
            if len(items) == budget or trials == cap:
                break
        active = more
    stop = "budget" if len(items) == budget else "cap" if trials == cap else "exhausted"
    return {"items": items, "trials": trials, "invalid": invalid, "stop": stop}
