"""Count admissible target orders for seam-local predicates with shared panel slots."""

from collections import Counter, defaultdict
from functools import lru_cache
from math import factorial, prod


def domains(keys):
    masks = defaultdict(int)
    for i, k in enumerate(keys):
        masks[k] |= 1 << i
    return tuple(masks[k] for k in keys)


def bits(mask):
    while mask:
        b = mask & -mask
        yield b.bit_length() - 1
        mask -= b


def count_orders(group, rules):
    """Each rule (i,j,pairs) permits these ordered partner slots at seam ends."""
    remaining = list(group)
    links = [{} for _ in group]
    for i, j, pairs in rules:
        a, b = {}, {}
        for x, y in pairs:
            if (x == y) != (i == j):
                continue
            a[x] = a.get(x, 0) | (1 << y)
            b[y] = b.get(y, 0) | (1 << x)
        for u, v, table in ((i, j, a), (j, i, b)):
            remaining[u] &= sum(1 << x for x in table)
            if u != v:
                last = links[u].get(v)
                if last is not None:
                    table = {k: m & last.get(k, 0) for k, m in table.items()}
                links[u][v] = table
    if not all(remaining):
        return 0

    @lru_cache(maxsize=32768)
    def visit(state):
        # A zero domain here denotes an already assigned slot.
        live = [i for i, m in enumerate(state) if m]
        if not live:
            return 1
        active = [i for i in live if any(state[j] for j in links[i])]
        if not active:
            by_mask = Counter(state[i] for i in live)
            if all(mask.bit_count() == n for mask, n in by_mask.items()) and sum(
                by_mask
            ) == combine(by_mask):
                return prod(factorial(n) for n in by_mask.values())
        u = min(active or live, key=lambda i: (state[i].bit_count(), -len(links[i])))
        total = 0
        for x in bits(state[u]):
            next_state = list(state)
            next_state[u] = 0
            for v in live:
                if u == v:
                    continue
                mask = state[v] & ~(1 << x)
                if v in links[u]:
                    mask &= links[u][v].get(x, 0)
                if not mask:
                    break
                next_state[v] = mask
            else:
                total += visit(tuple(next_state))
        return total

    try:
        return visit(tuple(remaining))
    finally:
        visit.cache_clear()


def combine(masks):
    out = 0
    for mask in masks:
        out |= mask
    return out
