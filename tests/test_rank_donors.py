import random
from itertools import combinations

from experiments.structure.rank_donors import minimum, recover


def test_minimum():
    rng = random.Random(730)
    for _ in range(200):
        sets = [
            {i for i in range(7) if rng.random() < 0.45}
            for _ in range(rng.randrange(9))
        ]
        ref = next(
            (
                n
                for n in range(8)
                for subset in combinations(range(7), n)
                if all(s.intersection(subset) for s in sets)
            ),
            None,
        )
        w = minimum(sets)
        assert ref == (None if w is None else len(w))


def test_conflicting_extra_panel():
    x = {"a": (0,), "b": (1,)}
    y = {"a": (2,), "b": (1,)}
    support = {
        "a": {"ids": [0, 1], "near": [[2], [1]]},
        "b": {"ids": [1, 0], "near": [[1], [2]]},
    }
    assert recover(x, y, support, 1) == (True, (0,))
    assert recover(x, y, support, 2) == (False, (0,))
    assert recover(y, x, support, 2) == (False, None)
    assert recover(x, x, support, 2) == (True, ())
