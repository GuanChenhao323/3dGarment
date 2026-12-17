import itertools
import random

from coincident_amounts import partition, solve


def test_exact_with_ties_against_cartesian_enumeration():
    rng = random.Random(8)
    rec = {"values": [0, 1, 2], "middle": 1}
    changed = 0
    for _ in range(60):
        rows = [[rng.randrange(256) for _ in range(3)] for _ in range(4)]

        def score(x, rows=rows):
            alive = 255
            total = 0
            for row, j in zip(rows, x, strict=True):
                alive &= row[j]
                total += row[j].bit_count()
            return -alive.bit_count(), -total, tuple([1, 0, 2].index(j) for j in x)

        choice = min(itertools.product(range(3), repeat=4), key=score)
        z = solve([rec] * 4, rows, 255)
        assert z["coincident"] == list(choice)
        changed += z["optimum"] > z["baseline"]
    assert changed


def test_intersections_follow_support_and_jaccard():
    a = 2**32 - 1
    b = a << 1
    assert partition({1: a, 2: b, 3: a | b, 4: b}) == [((1, 3), a), ((2, 4), b)]
