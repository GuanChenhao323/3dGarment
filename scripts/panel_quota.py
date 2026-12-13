"""Retain alternatives for panel and seam counts under a fixed substitution budget."""

from collections import defaultdict

from anonymous_pattern import CLOSE, END, LIMIT, MAX_LIVE, NEXT, context
from panel_interfaces import CAP, HOSTS, canonical, pieces, replace


def counts(t):
    return t.count(END) + t.count(NEXT), sum(a >= CLOSE for a in t)


def reserves(paths):
    """Best Local substitution per count pair absent from the input pool."""
    bank = defaultdict(dict)
    hosts = []
    old = set()
    seen = set()
    for i, a in enumerate(paths):
        key = bytes(canonical(a))
        if key in seen:
            continue
        weight = (1 + len(seen) / 8) ** -2
        seen.add(key)
        old.add(counts(a))
        blocks = list(pieces(a))
        if len(hosts) < HOSTS:
            hosts.append((i, bytes(a), weight, blocks))
        contributed = set()
        for p in blocks:
            k = p.key("local")
            if (k, p.norm) in contributed:
                continue
            contributed.add((k, p.norm))
            row = bank[k].setdefault(p.norm, [0.0, i, p, counts(p.word)])
            row[0] += weight
    best = {}
    for i, h, w, blocks in hosts:
        n, m = counts(h)
        for p in blocks:
            x, y = counts(p.word)
            for vote, j, q, (u, v) in bank[p.key("local")].values():
                pair = (n - x + u, m - y + v)
                if (
                    pair in old
                    or len(h) - len(p.word) + len(q.word) > LIMIT
                    or len(p.start) + q.peak > MAX_LIVE
                ):
                    continue
                rank = (-w * vote, i, p.i, p.j, j, q.i, q.j)
                if pair not in best or rank < best[pair][0]:
                    best[pair] = (rank, h, p, q)
    for rank, h, p, q in sorted(best.values(), key=lambda a: a[0]):
        a = replace(h, p, q, "local")
        context(a)
        yield {
            "actions": list(a),
            "host": list(rank[1:4]),
            "donor": list(rank[4:]),
            "vote": -rank[0],
        }


def allocate(paths, local):
    """Replace the tail only. Shared candidates retain their native scores and order."""
    available = list(reserves(paths))
    cap = len(local)
    if cap > CAP:
        raise ValueError("Too many original proposals")
    needed = available[:cap]
    by_count = {counts(r["actions"]): r for r in needed}
    saved = set()
    for j, r in enumerate(local):
        key = counts(r["actions"])
        if key in by_count:
            if r["actions"] != by_count.pop(key)["actions"]:
                raise ValueError("Changed tie order")
            saved.add(j)
    if len(by_count) and cap < CAP:
        raise ValueError("Truncated input")
    keep = cap - len(by_count)
    for j in range(cap):
        if len(saved) == keep:
            break
        saved.add(j)
    selection = [local[j] for j in sorted(saved)]
    new = list(by_count.values())
    if len(selection) + len(new) != cap:
        raise ValueError("Changed budget")
    return selection, new, len(available)
