"""Rank distinct named multigraphs by exact integer upper bounds."""

from collections import defaultdict
from heapq import heappop, heappush
from itertools import count

import numpy as np

from experiments.structure import port_menus as menus

SCALE = 10**9
model = menus.model


def factorize(options):
    slots = sorted({p for p, _ in options})
    lookup = {p: i for i, p in enumerate(slots)}
    states = [[] for _ in slots]
    messages = []
    signatures = []
    edges = set()
    for j, (p, v) in enumerate(options):
        u = lookup[p]
        states[u].append(j)
        signature = menus.signature(v)
        signatures.append(signature)
        demands = defaultdict(list)
        for key, _, _ in model.contacts(p, v):
            a, b = key[:2]
            if a != b:
                i, h = lookup[a], lookup[b]
                edges.add((i, h))
                demands[h if u == i else i].append(key[2:])
        messages.append({k: tuple(sorted(v)) for k, v in demands.items()})
    for i, ids in enumerate(states):
        ids.append(len(options) + i)
        signatures.append(None)
        messages.append({})
    pairs = []
    for a, b in sorted(edges):
        left = [messages[j].get(b, ()) for j in states[a]]
        right = [messages[j].get(a, ()) for j in states[b]]
        if set(left) != set(right):
            raise ValueError("Missing reciprocal support")
        labels = {k: i for i, k in enumerate(sorted(set(left)))}
        pairs.append(
            (a, b, *[np.array([labels[v] for v in values]) for values in (left, right)])
        )
    return states, signatures, pairs


def prices(scores, factors, cycles=4):
    states, _, pairs = factors
    raw = np.rint(scores.T * SCALE)
    if not np.isfinite(raw).all() or np.abs(raw).max() > 1e14:
        raise ValueError("Unsafe score range")
    cash = np.zeros((len(raw) + len(states), scores.shape[0]), dtype=np.int64)
    cash[: len(raw)] = raw
    order = []
    for a, b, l, r in pairs:
        left, right = np.array(states[a]), np.array(states[b])
        x, y = np.argsort(l), np.argsort(r)
        ix = np.r_[0, np.flatnonzero(np.diff(l[x])) + 1]
        iy = np.r_[0, np.flatnonzero(np.diff(r[y])) + 1]
        order.append((left[x], right[y], (left, l), (right, r), ix, iy))
    for _ in range(cycles):
        for x, y, left, right, ix, iy in order:
            a = np.maximum.reduceat(cash[x], ix, axis=0)
            b = np.maximum.reduceat(cash[y], iy, axis=0)
            change = (b - a) // 2
            cash[left[0]] += change[left[1]]
            cash[right[0]] -= change[right[1]]
    return cash.T


def domain_data(factors, values):
    states, signatures, pairs = factors
    order = []
    graphs = []
    costs = []
    tests = []
    for ids in states:
        ranks = sorted(ids, key=lambda j: (-values[j], j))
        order.append(ranks)
        costs.append([int(values[j]) for j in ranks])
        groups = defaultdict(int)
        for t, j in enumerate(ranks):
            groups[signatures[j]] |= 1 << t
        graphs.append([groups[signatures[j]] for j in ranks])
    for a, b, l, r in pairs:
        both = []
        for slot, colors in [(a, l), (b, r)]:
            by_state = dict(zip(states[slot], colors.tolist(), strict=True))
            membership = defaultdict(int)
            labels = [by_state[j] for j in order[slot]]
            for pos, c in enumerate(labels):
                membership[c] |= 1 << pos
            both.append((labels, membership))
        tests.append((a, b, *both))
    return order, costs, graphs, tests


def best(mask):
    return (mask & -mask).bit_length() - 1


def search(factors, raw, values, k=4, limit=20000):
    order, costs, graphs, tests = domain_data(factors, values)
    _, signatures, _ = factors
    n = len(order)
    domain = tuple((1 << len(v)) - 1 for v in order)
    heap = []
    seq = count()

    def push(d, upper):
        heappush(heap, (-upper, next(seq), tuple(d)))

    push(domain, sum(x[0] for x in costs))
    chosen = set()
    result = []
    visited = 0
    while heap and len(result) < k and visited < limit:
        neg, _, domain = heappop(heap)
        visited += 1
        rank = [best(x) for x in domain]
        for a, b, (left, ml), (right, mr) in tests:
            c = left[rank[a]]
            if c == right[rank[b]]:
                continue
            # Feasibility requires both or neither endpoint to choose c.
            for accept in (True, False):
                d = list(domain)
                d[a] &= ml[c] if accept else ~ml[c]
                d[b] &= mr[c] if accept else ~mr[c]
                if d[a] and d[b]:
                    slot = b if accept else a
                    loss = costs[slot][rank[slot]] - costs[slot][best(d[slot])]
                    push(d, -neg - loss)
            break
        else:
            selected = tuple(order[i][rank[i]] for i in range(n))
            key = tuple(signatures[j] for j in selected)
            ids = sorted(j for j in selected if j < len(raw))
            exact = sum(round(float(raw[j]) * SCALE) for j in ids)
            if exact != -neg:
                raise ValueError("Reparametrization drift")
            if any(key) and key not in chosen:
                result.append((exact, ids))
                chosen.add(key)
            if len(result) == k:
                break
            d = list(domain)
            for a, r in enumerate(rank):
                same = graphs[a][r]
                d[a] = domain[a] & ~same
                if d[a]:
                    push(d, -neg - costs[a][r] + costs[a][best(d[a])])
                d[a] = domain[a] & same
    return result, visited, bool(heap and len(result) < k)
