from types import SimpleNamespace

import numpy as np
import pytest

from experiments.structure.bounded_gather_direction import direction, peak, request


def test_receiving_length_sets_edit():
    ops = [
        ["seam_equal", "a", "b"],
        ["gather", "c", "d", 1.1],
        ["gather", "a", "b", 2.99],
    ]

    def get(k):
        return {("d",): 100, ("b",): 200}[k]

    assert request(ops, get) == (2, 200, 2.99 - 25 / 200)
    assert request(ops, lambda k: 100) == (1, 100, 1.1 + 25 / 100)
    assert request(ops, lambda k: 1) is None


def test_reflect():
    a = np.array([2.0, 1.0])
    v = np.array([-1.0, 3.0])
    p = direction(a, v, False)
    q = direction(a, v, True)
    assert np.isclose(p @ a, q @ a) and np.isclose(q @ q, 1)
    assert np.allclose(direction(a, q, True), p)
    with pytest.raises(ValueError):
        direction(a, np.zeros(2), False)


def test_interior_control_motion():
    def example(y):
        edge = SimpleNamespace(
            pts=[np.array([0, 0]), np.array([2, y]), np.array([3, 0])]
        )
        return SimpleNamespace(panels={"p": SimpleNamespace(edges=[edge])})

    assert peak(example(11), example(-1)) == 12
