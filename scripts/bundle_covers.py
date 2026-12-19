"""Search compatible masks and bundles for several realizations of one panel graph."""

import heapq
import math
from collections import defaultdict
from itertools import count
from pathlib import Path

from audit_bundle_counts import decode
from boundary_bundles import compile_actions
from decode_boundary_bundles import covered

SPEC = Path("docs/cover-votes.md")
BRANCHES = ("fixed", "open")
TEMPS = (1, 3)
FIT = "a2c179d1c22d4bc634e5c8f945d205cce74a3953e90d46a7f1a4eaeaf59d6995"


def bits(x):
    while x:
        low = x & -x
        yield low.bit_length() - 1
        x ^= low


def domains(dec, scores, base, fixed, cap):
    active = {k[0] for k, j in zip(dec.keys, base, strict=True) if len(k) == 1 and j}
    for g, (key, choices, j) in enumerate(zip(dec.keys, dec.vocab, base, strict=True)):
        if not active.issuperset(key):
            if j:
                raise ValueError("Orphan seam")
            continue
        if len(key) == 1:
            ids = range(1, len(choices))
        elif fixed and key[0] != key[1]:
            ids = range(1, len(choices)) if j else [0]
        else:
            ids = range(len(choices))
        offset = int(dec.offsets[g])
        ranked = sorted(ids, key=lambda x: (-scores[offset + x], x))
        use = ranked[:cap]
        if j not in use:
            use.append(j)
        yield g, use


def incidence(dec, groups):
    universe = defaultdict(set)
    occupied = {}
    for g, ids in groups:
        key = dec.keys[g]
        for j in ids:
            ports = covered(key, dec.vocab[g][j])
            if len(set(ports)) != len(ports):
                raise ValueError("Reused edge")
            occupied[g, j] = set(ports)
            for panel, edge in ports:
                universe[panel].add((panel, edge))
    for g, ids in groups:
        key = dec.keys[g]
        for j in ids:
            ports = occupied[g, j]
            if len(key) == 1:
                ports = universe[key[0]] - ports
            yield g, j, sorted(ports)


def enumerate_covers(dec, z, base, fixed, cap=8, limit=128, budget=2000):
    # Cover columns represent a local choice or an occupied/free edge position.
    groups = list(domains(dec, z, base, fixed, cap))
    cols = {g: i for i, (g, _) in enumerate(groups)}
    rows = []
    value = []
    for g, j, ports in incidence(dec, groups):
        mask = 1 << cols[g]
        for k in ports:
            mask |= 1 << cols.setdefault(k, len(cols))
        rows.append((g, j, mask))
        h = int(dec.offsets[g])
        value.append(float(z[h + base[g]]) - float(z[h + j]))
    choices = [0] * len(cols)
    for i, (_, _, mask) in enumerate(rows):
        for c in bits(mask):
            choices[c] |= 1 << i
    erase = []
    for _, _, mask in rows:
        block = 0
        for c in bits(mask):
            block |= choices[c]
        erase.append(block)
    queue = []
    tick = count()

    def push(taken, available, need, cost):
        while need:
            size = cap + 3
            bound = cost
            for c in bits(need):
                options = choices[c] & available
                if not options:
                    return
                n = options.bit_count()
                if n < size:
                    size = n
                    branch = options
                    if size == 1:
                        break
                if c < len(groups):
                    # Each group has rows in descending score order.
                    bound += value[(options & -options).bit_length() - 1]
            if size != 1:
                break
            j = branch.bit_length() - 1
            taken |= branch
            available &= ~erase[j]
            need ^= rows[j][2]
            cost += value[j]
            if not math.isfinite(cost):
                raise ValueError("Nonfinite score")
        if not need:
            bound = cost
            branch = 0
        heapq.heappush(
            queue,
            (bound, need.bit_count(), next(tick), taken, available, need, cost, branch),
        )

    push(0, (1 << len(rows)) - 1, (1 << len(cols)) - 1, 0.0)
    popped = bad = 0
    found = {}
    while queue and len(found) < limit and popped < budget:
        _, _, _, taken, available, need, cost, options = heapq.heappop(queue)
        popped += 1
        if need:
            for j in bits(options):
                push(
                    taken | (1 << j),
                    available & ~erase[j],
                    need ^ rows[j][2],
                    cost + value[j],
                )
            continue
        ids = list(base)
        chosen = {}
        for j in bits(taken):
            g, t, _ = rows[j]
            ids[g] = t
            chosen[dec.keys[g]] = dec.vocab[g][t]
        try:
            compile_actions(chosen)
        except ValueError:
            bad += 1
            continue
        if cost < -1.0e-5:
            raise ValueError("Incumbent was not optimal")
        found[tuple(ids)] = max(0.0, cost)
    stop = "exhausted" if not queue else "limit" if len(found) == limit else "budget"
    if tuple(base) not in found:
        if stop == "exhausted":
            raise ValueError("Original cover lost")
        if len(found) == limit:
            del found[max(found, key=found.get)]
        found[tuple(base)] = 0.0
    return found, {"popped": popped, "invalid": bad, "stop": stop, "n": len(found)}


def graph(dec, ids):
    return tuple(
        (g, len(dec.vocab[g][j])) for g, j in enumerate(ids) if j and not dec.panels[g]
    )


def aggregate(found, base, key, temp):
    by = defaultdict(list)
    for ids in found:
        by[key(ids)].append(ids)

    def rank(ids):
        return found[ids], ids != base, ids

    def group(k):
        mass = math.fsum(math.exp(-found[q] / temp) for q in by[k])
        return -mass, k != key(base), k

    winner = min(by, key=group)
    return min(by[winner], key=rank)


def search(dec, z, v, branch):
    decode(dec.keys, dec.vocab, v)
    base = tuple(v["picks"])
    found, stats = enumerate_covers(dec, z, base, branch == "fixed")
    graphs = {ids: graph(dec, ids) for ids in found}
    selected = {
        branch + str(t): aggregate(found, base, graphs.__getitem__, t) for t in TEMPS
    }
    menu = [
        {"moves": [[i, x] for i, x in enumerate(q) if base[i] != x], "cost": d}
        for q, d in found.items()
    ]
    return selected, {**stats, "graphs": len(set(graphs.values())), "menu": menu}
