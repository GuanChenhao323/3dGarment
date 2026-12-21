import numpy as np

from experiments.structure.contact_instructions import (
    choose,
    emit,
    groups,
    role,
    vis,
    weights,
)


def test_kernel_weights():
    k = vis.x.kernel(np.eye(6), 2)
    w = weights(k, [0, 2, 3], [4, 5])
    y = np.array([[1.0, -2], [2, 3], [5, 6]])
    assert np.allclose(w @ y, vis.x.ridge(k, 4, np.array([0, 2, 3]), y))


def test_interval_intersection():
    samples = [[(3, 1.2, 100.0), (4, 1.22, 100.0)], [(3, 1.2, 100.0), (4, 2.0, 100.0)]]
    assert choose(samples, np.array([[0.1, 0.9]]))[0] == ((3, 4), 1.185)
    assert choose([samples[1]], np.ones((1, 1))) == [None]
    assert choose([[(1, 0.1, 0.0)]], np.ones((1, 1))) == [((1,), 0.0)]


def test_address_sort_and_donor():
    s = [(("b", 0), ("a", 2), 0), (("a", 1), ("b", 2), 1), (("a", 4), ("a", 3), 0)]
    assert groups(s) == {("a", "a", 1): [(2, 1)], ("a", "b", 2): [(1, 0), (0, 1)]}
    for r in (0, 1):
        for op in (0, ["ease", 0, 0.04], ["gather", 1, 1.35]):
            assert emit(role(op, r), op[2] if op else 0, r) == op
