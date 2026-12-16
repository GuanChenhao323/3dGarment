"""Exact cover with secondary columns for optional, mutually exclusive pair groups."""

from functools import lru_cache


class Limit(Exception):
    pass


def covers(n, options, limit=200000):
    """Each option has a port bitset, group number and scores for two images."""
    if n < 1 or any(
        bits < 1 or bits >= 1 << n or g < 0 or len(values) != 2
        for bits, g, values in options
    ):
        raise ValueError("Malformed port option")
    by_port = [[] for _ in range(n)]
    for j, (mask, _, _) in enumerate(options):
        while mask:
            bit = mask & -mask
            by_port[bit.bit_length() - 1].append(j)
            mask ^= bit
    count = 0

    @lru_cache(None)
    def visit(need, blocked):
        nonlocal count
        count += 1
        if count > limit:
            raise Limit
        if not need:
            return (1, 0, 0, ((0.0, ()), (0.0, ())))
        current = need
        branch = None
        while current:
            bit = current & -current
            current ^= bit
            choices = []
            for j in by_port[bit.bit_length() - 1]:
                mask, g, _ = options[j]
                if not (mask & ~need or blocked >> g & 1):
                    choices.append(j)
            if not choices:
                return None
            if branch is None or len(choices) < len(branch):
                branch = choices
                if len(branch) == 1:
                    break
        total = union = 0
        required = -1
        best = [None, None]
        for j in branch:
            mask, g, scores = options[j]
            child = visit(need ^ mask, blocked | 1 << g)
            if child is None:
                continue
            number, possible, must, tops = child
            total += number
            union |= possible | 1 << j
            required &= must | 1 << g
            for k, (val, ids) in enumerate(tops):
                candidate = (val + scores[k], (j, *ids))
                if best[k] is None or candidate[0] > best[k][0]:
                    best[k] = candidate
        if not total:
            return None
        return total, union, required, tuple(best)

    try:
        result = visit((1 << n) - 1, 0)
        return count, result
    finally:
        visit.cache_clear()


def unique(choices, possible, must):
    """Compare the projection of every possible nonempty group at four resolutions."""
    observed = {}
    for j, (g, option) in enumerate(choices):
        if possible >> j & 1:
            if not must >> g & 1:
                return (False,) * 4
            projections = (
                len(option),
                tuple((a, b) for a, b, _ in option),
                tuple((a, b, t % 2) for a, b, t in option),
                tuple(map(tuple, option)),
            )
            hits = observed.setdefault(g, [set() for _ in projections])
            for group, value in zip(hits, projections, strict=True):
                group.add(value)
    return tuple(
        all(len(group[k]) == 1 for group in observed.values()) for k in range(4)
    )
