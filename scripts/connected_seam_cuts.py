"""Connected bipartitions of a sewing graph with a bounded number of exposed ports."""

from itertools import combinations

from stitch_topology import contour_key


def rings(table):
    seen = set()
    loops = []
    for i in range(len(table)):
        if i in seen:
            continue
        j = i
        loop = []
        while j not in seen:
            if j not in range(len(table)):
                raise ValueError("Bad successor")
            loop.append(j)
            seen.add(j)
            j = table[j][0]
        if j != i:
            raise ValueError("Noncyclic boundary")
        loops.append(loop)
    return loops


def unpack(table):
    loops = rings(table)
    sizes = {j: len(c) for j, c in enumerate(loops)}
    addr = {e: (j, i) for j, c in enumerate(loops) for i, e in enumerate(c)}
    seams = []
    for i, (_, other, flip) in enumerate(table):
        if (other, flip) == (-1, -1):
            continue
        if other < 0 or i == other or table[other][1:] != (i, flip):
            raise ValueError("Unpaired edge")
        if i < other:
            seams.append((addr[i], addr[other], flip))
    return sizes, seams


def connected(mask, adj):
    stack = mask & -mask
    while stack:
        bit = stack & -stack
        mask ^= bit
        stack = (stack ^ bit) | (mask & adj[bit.bit_length() - 1])
    return not mask


def divisions(table, limit=4):
    """A bipartition is determined up to complement by its cut on a spanning tree."""
    loops = rings(table)
    n = len(loops)
    if n < 2:
        return
    pp = {e: j for j, c in enumerate(loops) for e in c}
    adj = [0] * n
    touch = [0] * n
    for e, (_, v, _) in enumerate(table):
        if v <= e or pp[v] == pp[e]:
            continue
        a, b = pp[e], pp[v]
        adj[a] |= 1 << b
        adj[b] |= 1 << a
        touch[a] |= 1 << e
        touch[b] |= 1 << e
    parent = {0: -1}
    order = [0]
    for a in order:
        for b in range(n):
            if (adj[a] >> b) & 1 and b not in parent:
                parent[b] = a
                order.append(b)
    if len(order) != n:
        raise ValueError("Expected one connected component")
    below = [1 << j for j in range(n)]
    for j in order[:0:-1]:
        below[parent[j]] |= below[j]
        touch[parent[j]] ^= touch[j]
    all_ = (1 << n) - 1
    for k in range(1, min(n - 1, limit) + 1):
        for crossing in combinations(range(1, n), k):
            side = ports = 0
            for j in crossing:
                side ^= below[j]
                ports ^= touch[j]
            if (
                ports.bit_count() > limit
                or not connected(side, adj)
                or not connected(all_ ^ side, adj)
            ):
                continue
            ends = [i for i in pp if (ports >> i) & 1]
            left = tuple(i if (side >> pp[i]) & 1 else table[i][1] for i in ends)
            right = tuple(table[i][1] for i in left)
            yield left, right


def piece(table, ports):
    """Return a canonical rooted transition table and port positions in traversal order."""
    cut = set(ports)
    if not cut or len(ports) != len(cut):
        raise ValueError("Ports must be distinct")

    def visit(first):
        q = [first]
        idx = {first: 0}
        seq = []
        exits = []
        for v in q:
            a, b, f = table[v]
            if a not in idx:
                idx[a] = len(q)
                q.append(a)
            if v in cut:
                b = -2
                exits.append(v)
            elif b >= 0:
                if b not in idx:
                    idx[b] = len(q)
                    q.append(b)
                b = idx[b]
            seq.append((idx[a], b, f))
        if set(exits) != cut:
            raise ValueError("Disconnected cut")
        return tuple(seq), tuple(exits)

    return min(visit(i) for i in ports)


def cuts(table, limit=4):
    for left, right in divisions(table, limit):
        a, u = piece(table, left)
        b, v = piece(table, right)
        perm = tuple(v.index(table[i][1]) for i in u)
        yield a, b, perm, u, v


def join(a, b, perm):
    """Attach two canonical halves using an explicit port bijection."""
    i = [j for j, (_, v, _) in enumerate(a) if v == -2]
    k = [j for j, (_, v, _) in enumerate(b) if v == -2]
    if (
        not i
        or len(i) != len(k)
        or len(i) != len(perm)
        or sorted(perm) != list(range(len(k)))
    ):
        raise ValueError("Mismatched ports")
    n = len(a)
    table = list(a) + [(s + n, v + n if v >= 0 else v, f) for s, v, f in b]
    for x, p in zip(i, perm, strict=True):
        y = k[p] + n
        if table[x][2] != table[y][2]:
            raise ValueError("Different flip")
        table[x] = (table[x][0], y, table[x][2])
        table[y] = (table[y][0], x, table[y][2])
    return tuple(table)


def verify(a, b, perm, target):
    merged = join(a, b, perm)
    if contour_key(*unpack(merged)) != (target,):
        raise ValueError("Failed to reassemble the component")
