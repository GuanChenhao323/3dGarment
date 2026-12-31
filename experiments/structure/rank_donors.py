"""Exact minimum distinct training garments supplying the missing position lists."""

from functools import lru_cache


def minimum(groups):
    pool = tuple(sorted(set(map(frozenset, groups)), key=lambda g: (len(g), sorted(g))))
    if any(not row for row in pool):
        return None
    minimal = tuple(g for i, g in enumerate(pool) if not any(u <= g for u in pool[:i]))

    @lru_cache(None)
    def solve(rows):
        if not rows:
            return 0, ()
        options = []
        for candidate in sorted(rows[0]):
            left = tuple(g for g in rows if candidate not in g)
            n, w = solve(left)
            options.append((1 + n, (candidate, *w)))
        return min(options)

    n, w = solve(minimal)
    if len(set(w)) != n or not all(set(w) & g for g in pool):
        raise ValueError("Invalid witness")
    return w


def recover(original, target, support, cut):
    required = []
    conflict = set()
    for p, expected in target.items():
        ids = support[p]["ids"][:cut]
        offers = support[p]["near"][:cut]
        if len(set(ids)) != len(ids):
            raise ValueError("Repeated design")
        correct = {
            i for i, row in zip(ids, offers, strict=True) if tuple(row) == expected
        }
        conflict.update(set(ids) - correct)
        if original[p] != expected:
            required.append(correct)
    if not required:
        return True, ()
    w = minimum(required)
    eligible = set.intersection(*required) - conflict
    return bool(eligible), w
