from fractions import Fraction
from itertools import product

from experiments.structure.gather_link_specificity import count, dist


def test_count_matches_enumeration():
    for caps in ([2, 1, 1], [1, 3], [2, 2, 2], []):
        for stride in (1, 2, 3, 4):
            choices = [
                [j for j in range(len(caps)) if (i + j + 1) % stride]
                for i in range(sum(caps))
            ]
            assert count(caps, choices) == sum(
                [x.count(i) for i in range(len(caps))] == caps
                for x in product(*choices)
            )


def test_distribution():
    assert dist([Fraction(1), Fraction(1, 2), Fraction(1, 3)]) == [
        0,
        Fraction(1, 3),
        Fraction(1, 2),
        Fraction(1, 6),
    ]
