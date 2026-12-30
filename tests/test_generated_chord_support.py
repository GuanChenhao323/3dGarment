from itertools import permutations

import numpy as np

from experiments.structure import generated_chord_support as s


def test_only_edges_in_full_assignments():
    for mask in range(512):
        c = np.asarray([(mask >> i) & 1 for i in range(9)]).reshape(3, 3)
        truth = set()
        for p in permutations(range(3)):
            if not any(c[i, j] for i, j in enumerate(p)):
                truth.update(enumerate(p))
        assert set(s.viable(c)) == truth


def test_ambiguous_swaps_and_unique_addresses():
    a = s.port(({"a": 2, "b": 2}, [(("a", 0), ("b", 0), 1)]))
    assert s.unique(a, a) == {}

    def example(delta):
        return s.port(
            (
                {"a": 2 + delta, "b": 2, "c": 2},
                [(("a", 0), ("b", 0), 1), (("a", 1 + delta), ("c", 0), 0)],
            )
        )

    result = s.unique(example(0), example(2))
    assert len(result) == 4 and result["a", 1] == ("a", 3)
    assert s.unique(a, example(2)) is None


def test_no_partner():
    assert s.describe(None, []) == {"status": "reject"}
