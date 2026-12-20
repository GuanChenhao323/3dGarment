"""Anonymous prefixes of a paired traversal of the signed sewing structure."""

from collections import defaultdict
from hashlib import sha256
from struct import Struct

from fit_rooted_reader import Sewing
from fit_stitch_address_table import addresses, swap, vote
from prepare_anonymous import declaration
from stitch_topology import contour_key

CHANNELS = ("gap", "count", "bare")
METHODS = (*CHANNELS, "ends", "rooted", "named")
CUTS = (4, 8, 16, 32, 64)
ROW = Struct(">6H")


def shell(obj):
    return {
        "panels": [
            {"name": p["name"], "edges": [None] * len(p["edges"])}
            for p in obj["panels"]
        ],
        "stitches": obj["stitches"],
    }


class Walk(Sewing):
    def __init__(self, obj):
        super().__init__(obj)
        self.transitions = {}
        reduced = {}
        sizes = {}
        for p, n in self.size.items():
            ring = [(p, i) for i in range(n) if (p, i) in self.mate]
            sizes[p] = max(len(ring), 1)
            for j, u in enumerate(ring):
                nxt = ring[(j + 1) % len(ring)]
                gap = (nxt[1] - u[1] - 1) % n
                v, flag = self.mate[u]
                self.transitions[u] = (p, flag, nxt, ring[j - 1], v, gap)
                reduced[u] = (p, j)
        self.group = contour_key(
            sizes, [(reduced[a], reduced[b], self.mate[a][1]) for a, b in self.pairs]
        )

    def stream(self, a, b):
        queue = [a, b]
        ids = {a: 0, b: 1}
        panels = {}
        gap, count, bare = bytearray(), bytearray(), bytearray()
        for u in queue:
            p, f, nxt, prev, mate, span = self.transitions[u]
            panel = panels.setdefault(p, len(panels))
            for v in (nxt, prev, mate):
                if v not in ids:
                    ids[v] = len(queue)
                    queue.append(v)
            prefix = (panel, f, ids[nxt], ids[prev], ids[mate])
            count.extend(ROW.pack(*prefix, span))
            gap.extend(ROW.pack(*prefix, int(span > 0)))
            bare.extend(ROW.pack(*prefix, 0))
        return bytes(gap), bytes(count), bytes(bare)

    def queries(self):
        for a, b in self.pairs:
            for_key = {}
            for method, u, v in zip(
                CHANNELS, self.stream(a, b), self.stream(b, a), strict=True
            ):
                keys = []
                for k in (0, *reversed(CUTS)):
                    if k and k * ROW.size >= len(u):
                        continue
                    x, y = (u[: k * ROW.size], v[: k * ROW.size]) if k else (u, v)
                    keys.append(
                        (k, sha256(bytes([k]) + min(x, y)).digest(), x > y, x == y)
                    )
                for_key[method] = keys
            yield for_key


def named_keys(obj):
    for side, keys, rev, tie in addresses(obj):
        yield [
            (j, k, side ^ (rev if j == 2 else 0), bool(j == 2 and tie))
            for j, k in enumerate(keys)
        ]


def rooted_keys(walk):
    for keys in walk.signatures():
        yield [(j, k, rev, tie) for j, (k, rev, tie) in enumerate(keys)]


def examples(obj, walk):
    for row, root, named in zip(
        walk.queries(), rooted_keys(walk), named_keys(obj), strict=True
    ):
        yield {**row, "rooted": root, "named": named}


def train(objects):
    pools = {m: defaultdict(list) for m in METHODS if m != "ends"}
    groups = set()
    n = 0
    for obj in objects:
        g = shell(obj)
        w = Walk(g)
        groups.add(w.group)
        for qs, code in zip(examples(g, w), obj["relations"], strict=True):
            c, z, _ = declaration(code)
            dec = (c, z)
            flipped = (swap(c), z)
            for m, levels in qs.items():
                for j, k, rev, tie in levels:
                    if not tie:
                        pools[m][j, k].append(flipped if rev else dec)
            n += 1
    bank = {}
    for name, values in pools.items():
        bank[name] = {
            k: (vote(l), sum(1 << c for c in {c for c, _ in l}))
            for k, l in values.items()
        }
        values.clear()
    return bank, groups, n


def select(levels, table, method):
    tied = True
    supported = 0
    result = None
    for j, k, rev, tie in levels:
        if method == "ends" and j not in (0, 4):
            continue
        if tie:
            if method == "rooted" and j == 0:
                break
            continue
        tied = False
        if (j, k) not in table:
            continue
        (c, value), mask = table[j, k]
        if rev:
            c = swap(c)
            mask = sum(1 << swap(t) for t in range(5) if mask & (1 << t))
        supported |= mask
        if result is None:
            op = 0 if not c else ["ease" if c < 3 else "gather", (c - 1) % 2, value]
            result = (op, j, mask)
    if result is None:
        return [0, -2 if tied else -1, 0, 0]
    return [*result, supported]


def predict(g, bank, groups):
    w = Walk(g)
    outputs = {m: [] for m in METHODS}
    for qs in examples(g, w):
        for m in METHODS:
            key = "gap" if m == "ends" else m
            outputs[m].append(select(qs[key], bank[key], m))
    return {
        "unseen": w.group not in groups,
        "group": sha256(repr(w.group).encode()).hexdigest(),
        "policies": outputs,
    }
