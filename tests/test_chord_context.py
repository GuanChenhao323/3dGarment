import pytest

from experiments.structure import chord_context as c


def test_cyclic_gap():
    assert c.free_counts(6, [3]) == {3: 5}
    assert c.free_counts(7, [5, 1, 2]) == {1: 0, 2: 2, 5: 2}
    with pytest.raises(ValueError):
        c.free_counts(4, [0, 0])


def test_shift_is_not_a_subdivision():
    src = {"a": 6, "b": 3}
    dst = {"c": 6, "d": 4}
    m = {("a", 0): ("c", 4), ("a", 2): ("c", 0), ("b", 0): ("d", 0)}
    rows = c.classify(src, dst, m, list(reversed(m.values())))
    assert rows == [(False, True, [2, 1]), (True, False, [0])]
    with pytest.raises(ValueError):
        c.classify(src, {"c": 6, "d": 3}, m, list(m.values()))
