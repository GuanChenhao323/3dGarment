"""Exact finite summation over positions exposed by adjacent sewing panels."""

from collections import defaultdict
from itertools import combinations, islice
from math import inf

import numpy as np
from anonymous_pattern import LIMIT, MAX_LIVE
from conditional_links import occupied


class Limit(Exception):
    """An explicit resource rejection. No partial mass may be returned."""


def enumerate_local(masks, groups):
    sites = defaultdict(list)
    for i, options in enumerate(groups):
        for x in sorted(options):
            bits = x
            while bits:
                low = bits & -bits
                sites[low].append((i, x))
                bits ^= low
    now = [0] * len(groups)

    def visit(left):
        if not left:
            yield tuple(now)
            return
        low = left & -left
        for i, x in sites[low]:
            if not now[i] and not x & ~left:
                now[i] = x
                yield from visit(left ^ x)
                now[i] = 0

    for m in sorted(masks):
        for values in visit(m):
            yield m, values


class Table:
    def __init__(self, axes, rows, node):
        self.axes = tuple(axes)
        self.rows = rows
        self.node = node
        self.index = {}

    def buckets(self, axes):
        if axes not in self.index:
            index = defaultdict(list)
            cols = [self.axes.index(k) for k in axes]
            for i, r in enumerate(self.rows):
                index[tuple(r[c] for c in cols)].append(i)
            self.index[axes] = index
        return self.index[axes]


def join_data(a, b):
    axes = tuple(sorted(set(a.axes) & set(b.axes)))
    if not axes:
        return inf, None, None
    u, v = a.buckets(axes), b.buckets(axes)
    n = sum(len(t) * len(v.get(k, ())) for k, t in u.items())
    return n, u, v


def join(tape, a, b):
    _, u, v = join_data(a, b)
    ac = [i for i, x in enumerate(a.axes) if x not in b.axes]
    bc = [i for i, x in enumerate(b.axes) if x not in a.axes]
    axes = [a.axes[i] for i in ac] + [b.axes[i] for i in bc]
    left, right, groups = [], [], []
    rows = {}
    for k, ids in u.items():
        if k not in v:
            continue
        for i in ids:
            x = tuple(a.rows[i][c] for c in ac)
            for j in v[k]:
                out = x + tuple(b.rows[j][c] for c in bc)
                groups.append(rows.setdefault(out, len(rows)))
                left.append(i)
                right.append(j)
    if not rows:
        raise ValueError("Empty join")
    node = tape.add(groups, [(a.node, left), (b.node, right)])
    return Table(axes, list(rows), node)


def prune(tape, factors):
    # Remove only rows that lack even a single supporting opposite endpoint.
    owners = defaultdict(list)
    for i, f in enumerate(factors):
        for j, k in enumerate(f.axes):
            owners[k].append((i, j))
    if any(len(pair) != 2 for pair in owners.values()):
        raise ValueError("Dangling endpoint")
    while True:
        labels = [[{r[j] for r in f.rows} for j in range(len(f.axes))] for f in factors]
        needed = defaultdict(list)
        for (i, j), (u, v) in owners.values():
            a, b = labels[i][j], labels[u][v]
            if not a <= b:
                needed[i].append((j, b))
            if not b <= a:
                needed[u].append((v, a))
        if not needed:
            return
        for i, cols in needed.items():
            f = factors[i]
            keep = [j for j, r in enumerate(f.rows) if all(r[c] in s for c, s in cols)]
            if not keep:
                raise ValueError("Empty domain")
            f.rows = [f.rows[j] for j in keep]
            f.node = tape.add(np.arange(len(keep)), [(f.node, keep)])


def priority(a, b):
    n, _, _ = join_data(a, b)
    if n == inf:
        return (inf, inf)
    # Estimate the maximum number of distinct projected rows left at the cut.
    size = 1
    for f, h in ((a, b), (b, a)):
        for axis in f.axes:
            if axis not in h.axes:
                size *= len(f.buckets((axis,)))
    return (min(n, size) + n / 20, n)


class Tape:
    """Node zero holds the slot logits. A row selects one arc, each arc visits its children."""

    def __init__(self):
        self.steps = []
        self.cost = 0

    def add(self, groups, children):
        groups = np.asarray(groups, dtype=int)
        children = [(n, np.asarray(i, dtype=int)) for n, i in children]
        if not len(groups) or any(ids.shape != groups.shape for _, ids in children):
            raise ValueError("Bad circuit")
        self.steps.append((groups, int(groups.max() + 1), children))
        return len(self.steps)

    def finish(self, factors):
        active = list(factors)
        while any(f.axes for f in active):
            (_, n), i, j = min(
                (priority(a, b), i, j)
                for (i, a), (j, b) in combinations(enumerate(active), 2)
            )
            self.cost += n
            if n > 250000 or self.cost > 1500000:
                raise Limit("contraction")
            b = active.pop(j)
            a = active.pop(i)
            active.append(join(self, a, b))
        if any(len(f.rows) != 1 for f in active):
            raise ValueError("Multiple roots")
        self.add([0], [(f.node, [0]) for f in active])

    def posterior(self, z):
        values = [np.asarray(z, dtype=float)]
        weights = []
        for g, n, ch in self.steps:
            val = sum(values[k][idx] for k, idx in ch)
            out = np.full(n, -np.inf)
            np.logaddexp.at(out, g, val)
            values.append(out)
            weights.append(np.exp(val - out[g]))
        mass = [np.zeros_like(a) for a in values]
        mass[-1][0] = 1.0
        for i, (g, _, ch) in reversed(list(enumerate(self.steps))):
            w = weights[i] * mass[i + 1][g]
            for k, idx in ch:
                np.add.at(mass[k], idx, w)
        return float(values[-1][0]), mass[0]

    def best(self, z, utility):
        scores = [np.asarray(z, dtype=float)]
        totals = [np.asarray(utility, dtype=float)]
        paths = []
        for g, n, ch in self.steps:
            t = sum(totals[k][idx] for k, idx in ch)
            s = sum(scores[k][idx] for k, idx in ch)
            best = np.full(n, -np.inf)
            np.maximum.at(best, g, t)
            mask = t == best[g]
            val = np.full(n, -np.inf)
            np.maximum.at(val, g[mask], s[mask])
            ok = mask & (s == val[g])
            path = np.full(n, len(g), dtype=int)
            np.minimum.at(path, g[ok], np.flatnonzero(ok))
            paths.append(path)
            totals.append(best)
            scores.append(val)
        ids = []
        stack = [(len(paths), 0)]
        while stack:
            k, j = stack.pop()
            if k == 0:
                ids.append(int(j))
            else:
                arc = paths[k - 1][j]
                stack.extend((n, i[arc]) for n, i in self.steps[k - 1][2])
        return (
            np.array(sorted(ids), dtype=int),
            float(totals[-1][0]),
            float(scores[-1][0]),
        )


def compile_cover(search, roster):
    tape = Tape()
    factors = []
    absent = []
    ends = defaultdict(dict)
    slots = {}
    loops = {}
    lengths = upper = lower = 0
    for j, (key, vals) in enumerate(zip(search.keys, search.vocab, strict=True)):
        start = int(search.offsets[j])
        if not set(key) <= roster:
            absent.append(start)
            continue
        axes = tuple(dict.fromkeys(key))
        panel = len(key) == 1
        options = vals[1:] if panel else vals
        rows = {}
        ids = [
            rows.setdefault(tuple(occupied(key, x, p) for p in axes), len(rows))
            for x in options
        ]
        node = tape.add(ids, [(0, np.arange(start + int(panel), start + len(vals)))])
        if panel:
            slots[key[0]] = node, {r[0]: i for r, i in rows.items()}
            lengths += 1 + max(map(len, options))
            upper += max(map(sum, options))
            lower += min(map(sum, options))
        else:
            for i, p in enumerate(axes):
                ends[p][j] = {r[i] for r in rows}
            if len(axes) == 1:
                loops[key[0]] = j, node, {r[0]: i for r, i in rows.items()}
            else:
                factors.append(Table([(j, p) for p in axes], list(rows), node))
    if set(slots) != set(roster):
        raise ValueError("Unknown roster")
    if lengths > LIMIT or upper // 2 > MAX_LIVE or not lower:
        raise Limit("length")
    if absent:
        factors.append(Table([], [()], tape.add([0], [(0, [j]) for j in absent])))
    for p, (node, masks) in slots.items():
        keys = list(ends[p])
        local = list(islice(enumerate_local(masks, list(ends[p].values())), 100001))
        if len(local) > 100000:
            raise Limit("local")
        children = [(node, [masks[m] for m, _ in local])]
        if p in loops:
            k, sub, index = loops[p]
            children.append((sub, [index[v[keys.index(k)]] for _, v in local]))
        cols = [i for i, j in enumerate(keys) if len(set(search.keys[j])) == 2]
        rows = {}
        groups = [
            rows.setdefault(tuple(v[i] for i in cols), len(rows)) for _, v in local
        ]
        factors.append(
            Table([(keys[i], p) for i in cols], list(rows), tape.add(groups, children))
        )
    prune(tape, factors)
    tape.finish(factors)
    return tape


def count_values(search, prob):
    if not np.allclose(
        np.add.reduceat(prob, search.offsets[:-1]), 1.0, atol=1e-8, rtol=0
    ):
        raise ValueError("Invalid slot masses")
    value = np.bincount(search.codes, weights=prob)[search.codes]
    value[search.is_panel] = 0
    return value
