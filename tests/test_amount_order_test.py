"""Cross-check calibration maxima with enumeration."""

import random
from fractions import Fraction

from experiments.structure import amount_order_test as m


def test_closed_intervals():
    assert m.interval(2, 100) == (Fraction(194, 100), Fraction(206, 100))
    assert m.interval(1.1, 0) == (Fraction(11, 10), 3)
    a = (0, 1, 2)
    assert m.concordance(a, (1, 2, 3)) is None
    assert m.concordance(a, (1, 2.1, 3)) == 2
    assert m.concordance(a, (0, 2.1, 3)) == 1
    assert m.concordance((1, 1, 2), (0, 2.1, 3)) == 0


def test_conflicts():
    assert m.curve([(1, 2, 3), (1, 1.3, 1.8)], False) is None
    assert m.curve([(1, 2, 3), (2, 1.3, 1.8)]) is None
    assert m.curve([(1, 2, 3), (2, 1.3, 1.8)], False) is not None
    assert m.curve([(1, 2, 3), (2, 1.3, 2)]) == {1: 2, 2: 2}


def test_maximum():
    rng = random.Random(237)
    for _ in range(32):
        bank = {
            j: [
                (rng.randrange(4), a := rng.uniform(1.1, 2.7), a + 0.3)
                for _ in range(rng.randrange(1, 4))
            ]
            for j in range(8)
        }
        best, _ = m.best_compatible(bank)

        def valid(seq):
            return all(x <= y or u > v for u, x, _ in seq for v, _, y in seq)

        largest = max(
            mask.bit_count()
            for mask in range(256)
            if valid([r for i in bank if mask >> i & 1 for r in bank[i]])
        )
        assert len(best) == largest


def test_paired_rank():
    def row(i, g, d, r, b):
        return {"rank": i, "group": [g], "gather": [[0, d, r, 100, b]]}

    seq = [
        row(1, 1, 0, 1.2, 0),
        row(2, 1, 0, 2, 1),
        row(3, 1, 1, 1.2, 1),
        row(4, 4, 0, 2, 0),
        row(5, 4, 0, 1.2, 1),
    ]
    z = m.rank_score(seq, "between")
    assert (z["plans"], z["images"], z["units"], z["score"]) == (2, 4, 2, 500000)
    assert m.rank_score(seq, "within")["score"] == -1
