"""Exact panel injection tests, retaining self seams and parallel edges."""

from collections import Counter
from functools import lru_cache


def restrict(layout, keep):
    sizes, links = layout
    return {p: n for p, n in sizes.items() if p in keep}, [
        (a, b, f) for a, b, f in links if a[0] in keep and b[0] in keep
    ]


def inventory(layout):
    nodes, links = layout
    count = Counter()
    for (a, _), (b, _), f in links:
        if f not in (0, 1) or a not in nodes or b not in nodes:
            raise ValueError("Invalid seam")
        count[a, b, int(f)] += 1
        if a != b:
            count[b, a, int(f)] += 1
    return {a: {b: (count[a, b, 0], count[a, b, 1]) for b in nodes} for a in nodes}


def embed(small, large, mode, signed_key=None, limit=100000):
    """Return a witness, a proof of absence, or an explicit unresolved flag."""
    if mode not in ("loose", "induced", "signed") or (
        mode == "signed" and signed_key is None
    ):
        raise ValueError("Unknown test")
    s, t = inventory(small), inventory(large)
    visits = 0
    want = signed_key(small) if mode == "signed" else None

    def compatible(u, v):
        if mode == "signed":
            return u == v
        return sum(u) <= sum(v) if mode == "loose" else sum(u) == sum(v)

    def fits(x, y):
        if not compatible(s[x][x], t[y][y]):
            return False
        # Positive off-diagonal multiplicities must fit distinct neighbors.
        a = sorted((sum(v) for p, v in s[x].items() if p != x and sum(v)), reverse=True)
        b = sorted((sum(v) for p, v in t[y].items() if p != y and sum(v)), reverse=True)
        return len(a) <= len(b) and all(
            i <= j for i, j in zip(a, b[: len(a)], strict=True)
        )

    @lru_cache(None)
    def accept(keep):
        return mode != "signed" or signed_key(restrict(large, keep)) == want

    sizes = {x: sum(map(sum, row.values())) for x, row in s.items()}

    def search(rest, target):
        nonlocal visits
        visits += 1
        if visits > limit:
            raise OverflowError("Embedding limit")
        if not rest:
            return target if accept(frozenset(target.values())) else None
        if len(set().union(*rest.values())) < len(rest):
            return None
        x = min(rest, key=lambda k: (len(rest[k]), -sizes[k], k))
        for y in sorted(rest[x]):
            nxt = {}
            for a, row in rest.items():
                if a != x:
                    vals = {b for b in row if b != y and compatible(s[x][a], t[y][b])}
                    if not vals:
                        break
                    nxt[a] = vals
            else:
                w = search(nxt, {**target, x: y})
                if w is not None:
                    return w
        return None

    if len(s) > len(t) or len(small[1]) > len(large[1]):
        return 0, {}, 0
    domain = {a: {b for b in t if fits(a, b)} for a in s}
    try:
        mapping = search(domain, {})
    except OverflowError:
        return -1, {}, visits
    if mapping is None:
        return 0, {}, visits
    check(small, large, mode, mapping, signed_key)
    return 1, mapping, visits


def check(small, large, mode, mapping, signed_key):
    if (
        set(mapping) != set(small[0])
        or len(set(mapping.values())) != len(mapping)
        or not set(mapping.values()) <= set(large[0])
    ):
        raise ValueError("Invalid injection")
    chosen = restrict(large, set(mapping.values()))
    lhs = Counter(tuple(sorted((mapping[a[0]], mapping[b[0]]))) for a, b, _ in small[1])
    rhs = Counter(tuple(sorted((a[0], b[0]))) for a, b, _ in chosen[1])
    if not lhs <= rhs or (mode != "loose" and lhs != rhs):
        raise ValueError("Invalid multiplicity")
    if mode == "signed" and signed_key(small) != signed_key(chosen):
        raise ValueError("Invalid signed subset")
