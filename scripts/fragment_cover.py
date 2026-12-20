"""Exact partitions of cyclic panel programs into connected induced fragments."""

from collections import Counter
from functools import lru_cache

from audit_ordered_instructions import annotated, match, rings
from connected_seam_cuts import rings as cycles


def bits(mask):
    while mask:
        b = mask & -mask
        yield b.bit_length() - 1
        mask ^= b


def graph(data, ops=None, truth=None):
    sizes, links = annotated(data, ops=ops, truth=truth)
    index = {(p, i): 0 for p, n in sizes.items() for i in range(n)}
    index.update((u, j) for j, u in enumerate(index))
    result = []
    for u in index:
        p, i = u
        nxt = index[p, (i + 1) % sizes[p]]
        if u not in links:
            result.append((nxt, -1, -1, 0))
        else:
            v, f, (k, d, _, _) = links[u]
            code = 1 if k == "seam_equal" else {"ease": 2, "gather": 4}[k] + int(d)
            result.append((nxt, index[v], int(f), code))
    return tuple(result)


class Layout:
    def __init__(self, table):
        self.table = table
        self.panels = cycles(table)
        n = len(self.panels)
        self.owner = [0] * len(table)
        for i, row in enumerate(self.panels):
            for u in row:
                self.owner[u] = i
        self.adj = [0] * n
        self.counts = [Counter() for _ in range(n)]
        for u, (_, v, _, _) in enumerate(table):
            if v < 0:
                continue
            i, j = self.owner[u], self.owner[v]
            if i != j:
                self.adj[i] |= 1 << j
                self.counts[i][j] += 1
        self.components = []
        left = (1 << n) - 1
        while left:
            new = left & -left
            part = 0
            while new:
                part |= new
                for i in bits(new):
                    new |= self.adj[i]
                new &= ~part
            left ^= part
            self.components.append(part)

    def fragments(self, width):
        """Enumerate every connected induced subset. Exclusions cost one per crossing stitch."""

        def visit(group, front, excluded, cost):
            if not front:
                yield group
                return
            bit = front & -front
            i = bit.bit_length() - 1
            rest = front ^ bit
            skip = cost + sum(c for j, c in self.counts[i].items() if (group >> j) & 1)
            if skip <= width:
                yield from visit(group, rest, excluded | bit, skip)
            keep = cost + sum(
                c for j, c in self.counts[i].items() if (excluded >> j) & 1
            )
            if keep <= width:
                yield from visit(
                    group | bit,
                    rest | (self.adj[i] & ~(group | excluded)),
                    excluded,
                    keep,
                )

        for i, adj in enumerate(self.adj):
            lower = (1 << i) - 1
            cost = sum(c for j, c in self.counts[i].items() if j < i)
            if cost <= width:
                yield from visit(1 << i, adj & ~lower, lower, cost)

    def code(self, mask, typed):
        inside = {u for i in bits(mask) for u in self.panels[i]}
        table = self.table
        starts = [u for u in inside if table[u][1] >= 0 and table[u][1] not in inside]
        if not starts:

            def color(u):
                _, _, f, r = table[u]
                return (len(self.panels[self.owner[u]]), f, r if typed else 0)

            counts = Counter(map(color, inside))
            rare = min(counts, key=lambda x: (counts[x], x))
            starts = [u for u in inside if color(u) == rare]

        def rooted(u):
            order = [u]
            ids = {u: 0}
            out = []
            for v in order:
                nxt, w, f, r = table[v]
                if nxt not in ids:
                    ids[nxt] = len(order)
                    order.append(nxt)
                if w in inside:
                    if w not in ids:
                        ids[w] = len(order)
                        order.append(w)
                    mate = ids[w]
                else:
                    mate = -1 if w < 0 else -2
                out.append((ids[nxt], mate, f, r if typed else 0))
            if len(order) != len(inside):
                raise ValueError("Disconnected piece")
            return tuple(out), tuple(order)

        return min(map(rooted, starts))


def partition(mask, available):
    """Minimum number of disjoint pieces with deterministic tie breaks."""
    by_vertex = {i: [] for i in bits(mask)}
    for m in sorted(available, key=lambda m: (-m.bit_count(), m)):
        if m & mask == m:
            by_vertex[(m & -m).bit_length() - 1].append(m)

    @lru_cache(None)
    def best(left):
        if not left:
            return ()
        if left in available:
            return (left,)
        result = None
        for m in by_vertex[(left & -left).bit_length() - 1]:
            if m & left != m:
                continue
            tail = best(left ^ m)
            if tail is not None and (result is None or 1 + len(tail) < len(result)):
                result = (m, *tail)
                if len(result) == 2:
                    break
        return result

    return best(mask)


def comparable(layout, typed):
    # Only types and donor direction enter this check. Neutral dummy scalars carry no measurements.
    sizes = {i: len(row) for i, row in enumerate(layout.panels)}
    addr = {v: (i, j) for i, row in enumerate(layout.panels) for j, v in enumerate(row)}
    links = {}
    for u, (_, v, f, r) in enumerate(layout.table):
        if v < 0:
            continue
        k = "seam_equal" if not typed or r == 1 else "ease" if r < 4 else "gather"
        links[addr[u]] = (
            addr[v],
            f,
            (k, bool(r % 2) if k != "seam_equal" else False, 1.0, 1.0),
        )
    return rings((sizes, links), False)


def verify(target, bank, recipe, typed, width):
    """Rebuild using the selected source edges. The target supplies only inter-piece joins."""
    out = {}
    owner = {}
    for i, (src, order, dest) in enumerate(recipe):
        table = bank[src]
        mapping = dict(zip(order, dest, strict=True))
        if len(mapping) != len(order):
            raise ValueError("Repeated source")
        nopen = 0
        for u, v in mapping.items():
            if v in out:
                raise ValueError("Overlap")
            nxt, w, f, r = table[u]
            if w >= 0 and w not in mapping:
                nopen += 1
                m = -2
            else:
                m = mapping[w] if w >= 0 else -1
            out[v] = (mapping[nxt], m, f, r)
            owner[v] = i
        if nopen > width:
            raise ValueError("Too many ports")
    if set(out) != set(range(len(target.table))):
        raise ValueError("Lost slot")
    for u, (nxt, v, f, r) in out.items():
        if v == -2:
            w = target.table[u][1]
            if w < 0 or owner[w] == owner[u] or out[w][1] not in (-2, u):
                raise ValueError("Invalid join")
            out[u] = nxt, w, f, r
    for u, row in out.items():
        if row[: 3 + int(typed)] != target.table[u][: 3 + int(typed)]:
            raise ValueError("Witness drift")
    formed = Layout(tuple(out[i] for i in range(len(out))))
    if match(comparable(formed, typed), comparable(target, typed)) < 3:
        raise ValueError("Independent check failed")
