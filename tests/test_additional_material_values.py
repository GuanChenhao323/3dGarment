import random
from fractions import Fraction as F
from itertools import combinations, product

from experiments.structure.additional_material_values import (
    bounds,
    combine,
    common,
    cover,
)


def test_zero_length_and_upper_bound():
    assert bounds(("ease", True, 0.2, 0)) == ("ease", 0, F(1, 2))
    assert bounds(("ease", False, 0, 90)) == ("ease", 0, F(1, 30))
    assert bounds(("gather", False, 1.5, 150)) == ("gather", F(147, 100), F(153, 100))


def test_common_union_counts_each_design_only_once():
    assert (
        common(
            [
                [["ease", "0", "1/2"], ["ease", "1/4", "1/3"]],
                [["ease", "1/2", "1/2"]],
                [["gather", "11/10", "inf"]],
            ]
        )
        == 2
    )
    assert common([]) == 0


def test_bijection_and_dominance():
    s = frozenset
    edges = {
        (0, 0): [s([1]), s([1, 2])],
        (0, 1): [s([5])],
        (1, 1): [s([3])],
        (1, 0): [s([2])],
    }
    assert combine(2, edges) == [s([1, 3]), s([2, 5])]
    assert combine(2, {(0, 0): [s()], (1, 0): [s()]}) == []


def test_minimum_against_exhaustive():
    rng = random.Random(321)
    for _ in range(80):
        items = {}
        for i in range(6):
            k = rng.choice(["ease", "gather"])
            a, b = sorted([rng.randrange(4), rng.randrange(4)])
            items[i] = (k, a, b)
        candidates = list(product(["ease", "gather"], range(4)))

        def valid(s, items=items):
            return all(
                any(t == k and lo <= p <= hi for t, p in s)
                for k, lo, hi in items.values()
            )

        m = next(
            n for n in range(7) if any(valid(s) for s in combinations(candidates, n))
        )
        assert len(cover(items)) == m
