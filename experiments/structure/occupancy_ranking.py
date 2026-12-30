"""Anonymous chord context and exact chance of a compatible occupancy edit."""

from collections import Counter
from functools import lru_cache
from math import atan2, comb, floor, hypot, log2, pi

from experiments.structure.occupancy_distance import check, masks


def turn(a, b):
    if not any(a) or not any(b):
        return None
    x, y = a
    u, v = b
    return atan2(x * v - y * u, x * u + y * v)


def features(points):
    n = len(points)
    vectors = [
        (float(u) - float(x), float(v) - float(y))
        for (x, y), (u, v) in zip(points, points[1:] + points[:1], strict=True)
    ]
    lengths = [hypot(*v) for v in vectors]
    mean = sum(lengths) / n
    ratios = [max(-8, min(8, floor(2 * log2(x / mean)))) if x else -9 for x in lengths]
    angles = [turn(vectors[i - 1], v) for i, v in enumerate(vectors)]

    def q(a, sign):
        if a is None:
            return -9
        val = sign * a * 6 / pi
        if abs(val - round(val)) < 1e-12:
            val = round(val)
        return (floor(val) + 6) % 12 - 6

    for i, z in enumerate(ratios):
        j = (i + 1) % n
        x, y = angles[i], angles[j]
        a, b = ratios[i - 1], ratios[j]
        yield (n, z, *min((q(x, 1), q(y, 1), a, b), (q(y, -1), q(x, -1), b, a)))


class Reader:
    widths = (0, 1, 2, 4, 6)

    def __init__(self):
        self.table = Counter()
        self.sewn = Counter()

    def add(self, data, points):
        u = masks(data)
        check(data[0] == {k: len(v) for k, v in points.items()})
        for k, p in points.items():
            for i, row in enumerate(features(p)):
                for w in self.widths:
                    key = row[:w]
                    self.table[key] += 1
                    if i in u[k]:
                        self.sewn[key] += 1

    def score(self, row):
        p = (self.sewn[()] + 1) / (self.table[()] + 2)
        size = None
        for w in self.widths[1:]:
            k = row[:w]
            p = (self.sewn[k] + 32 * p) / (self.table[k] + 32)
            if w == 1:
                size = p
        return size, p

    def rank(self, data, points):
        u = masks(data)
        check(data[0] == {k: len(v) for k, v in points.items()})
        scores = {"size": {}, "shift": {}, "local": {}}
        for k, p in points.items():
            z = [self.score(row) for row in features(p)]
            for i, (size, prob) in enumerate(z):
                scores["size"][k, i] = size
                scores["local"][k, i] = prob
                scores["shift"][k, i] = z[(i + len(z) // 2) % len(z)][1]
        result = {}
        for name, d in scores.items():
            result[name] = {}
            for tag, remove in (("add", False), ("drop", True)):
                pool = [key for key in d if (key[1] in u[key[0]]) == remove]
                # Stable sort respects the stream and cycle order.
                result[name][tag] = [
                    list(v) for v in sorted(pool, key=d.get, reverse=not remove)[:4]
                ]
        return result


def chance(sizes, counts, target, add, drop):
    """Count final masks once per assignment of degrees, ignoring equal-label permutations."""
    check(
        len(sizes) == len(counts) == len(target)
        and sum(target) - sum(counts) == add - drop
    )
    totals = Counter(target)
    values = tuple(sorted(totals))

    @lru_cache(None)
    def visit(i, left, a, b):
        if i == len(counts):
            return (1, 0) if a == b == 0 else (0, len(counts) + 1)
        total = 0
        changed = len(counts) + 1
        for j, d in enumerate(values):
            if not left[j] or d > sizes[i]:
                continue
            delta = d - counts[i]
            # At a minimum no panel both gains and loses an occupied position.
            x, y = max(delta, 0), max(-delta, 0)
            if x > a or y > b:
                continue
            after = left[:j] + (left[j] - 1,) + left[j + 1 :]
            ways, m = visit(i + 1, after, a - x, b - y)
            if ways:
                total += ways * comb(sizes[i] - counts[i], x) * comb(counts[i], y)
                changed = min(changed, m + int(d != counts[i]))
        return total, changed

    ways, m = visit(0, tuple(totals[d] for d in values), add, drop)
    visit.cache_clear()
    possible = comb(sum(sizes) - sum(counts), add) * comb(sum(counts), drop)
    check(0 < ways <= possible)
    return ways, possible, m
