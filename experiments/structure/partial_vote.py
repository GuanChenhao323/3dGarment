"""Maximum-weight simultaneous approval of a list with missing observations."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from functools import cache
from heapq import heappop, heappush
from itertools import count, pairwise

LIMIT = 20000


def accepts(item, action):
    role, value, length = item
    c, t = action
    if c != role:
        return False
    if not c:
        return True
    return abs(t - value) * length / (value + int(c < 3)) <= 3


def interval(item, values):
    c, t, length = item
    if not c or not length:
        return 0, len(values)
    radius = 3 * (t + int(c < 3)) / length
    lo = bisect_left(values, t - radius)
    hi = bisect_right(values, t + radius)
    # Use the checker arithmetic on both sides of floating point boundaries.
    while lo and accepts(item, (c, values[lo - 1])):
        lo -= 1
    while hi < len(values) and accepts(item, (c, values[hi])):
        hi += 1
    while lo < hi and not accepts(item, (c, values[lo])):
        lo += 1
    while lo < hi and not accepts(item, (c, values[hi - 1])):
        hi -= 1
    return lo, hi


def preference(action, original):
    c, t = action
    return (
        action != original,
        c != original[0],
        abs(t - original[1]) if c == original[0] else 0,
        c,
        t,
    )


def maximal(masks):
    out = []
    for m in sorted(set(masks), key=lambda x: (-x.bit_count(), x)):
        if not any((m & z) == m for z in out):
            out.append(m)
    return out


def column(items, values, original, restricted=False):
    # Abstentions belong to every mask. Their contribution cancels in each comparison.
    absent = sum(1 << i for i, v in enumerate(items) if v is None)
    masks = {}
    for c, nums in sorted(values.items()):
        if restricted and c != original[0]:
            continue
        events = defaultdict(int)
        for i, item in enumerate(items):
            if item is None or item[0] != c:
                continue
            lo, hi = interval(item, nums)
            events[lo] ^= 1 << i
            events[hi] ^= 1 << i
        mask = absent
        points = sorted(set(events) | {0, len(nums)})
        for a, b in pairwise(points):
            mask ^= events[a]
            indices = [a]
            if c == original[0]:
                k = bisect_left(nums, original[1], a, b)
                indices = [max(a, k - 1), min(b - 1, k)]
            for j in indices:
                op = c, nums[j]
                if mask not in masks or preference(op, original) < preference(
                    masks[mask], original
                ):
                    masks[mask] = op
    return [(m, masks[m]) for m in maximal(masks)]


def intersection(masks, start):
    for v in masks:
        start &= v
    return start


def solve(columns, weights, original, limit=LIMIT):
    if not columns or len(columns) != len(original) or not weights or min(weights) <= 0:
        raise ValueError("Empty program or invalid weights")
    full = (1 << len(weights)) - 1

    @cache
    def mass(mask):
        s = 0
        while mask:
            bit = mask & -mask
            s += weights[bit.bit_length() - 1]
            mask -= bit
        return s

    choices = [
        sorted(col, key=lambda z: (-mass(z[0]), preference(z[1], op)))
        for col, op in zip(columns, original, strict=True)
    ]
    marginal = [c[0] for c in choices]

    def merit(selected):
        joint = intersection((mask for mask, _ in selected), full)
        return (
            -mass(joint),
            -sum(mass(mask) for mask, _ in selected),
            tuple(preference(x[1], o) for x, o in zip(selected, original, strict=True)),
        )

    best = marginal
    score = merit(best)
    visited = 0
    order = count()
    queue = [(-mass(full), next(order), full)]
    seen = {full}
    while queue and queue[0][0] <= score[0]:
        if visited >= limit:
            return original, [z[1] for z in marginal], visited, 1
        _, _, state = heappop(queue)
        visited += 1
        selected = []
        split = None
        for col in choices:
            winner = next((z for z in col if z[0] & state == state), None)
            if winner is not None:
                selected.append(winner)
            else:
                if split is not None and len(split) == 1:
                    break
                parts = maximal(state & mask for mask, _ in col)
                if split is None or len(parts) < len(split):
                    split = parts
        if split is None:
            value = merit(selected)
            if value < score:
                best, score = selected, value
        else:
            for new in split:
                if new not in seen and -mass(new) <= score[0]:
                    seen.add(new)
                    heappush(queue, (-mass(new), next(order), new))
    return [z[1] for z in best], [z[1] for z in marginal], visited, 0
