import numpy as np

from experiments.structure.transition_amounts import levels, per_map, segment_hit


def test_one_parameter_for_all_coordinates_and_constant_column():
    p = np.array([[0.0, 1.0, 0.5], [1.0, 0.0, 0.5]])
    x = np.array([0.25, 0.75, 0.5])
    assert segment_hit(p, x, x)
    assert not segment_hit(p, np.zeros(3), np.array([0.3, 0.3, 1.0]))
    assert not segment_hit(p, x + [0, 0, 0.01], x + [0, 0, 0.02])
    assert not segment_hit(p, np.array([1.5, -1.0, 0.0]), np.array([2.0, 0.0, 1.0]))


def test_local_gap_and_transfer():
    a, b, c = [np.array([[x] for x in v]) for v in ([1.2], [1.2, 1.4], [1.2, 1.4, 1.6])]
    mark = [("gather", True, 1.2, None)]

    def evaluate(t):
        return levels(mark, [("gather", True, t, 130)], (a, b, c))

    assert evaluate(1.3) == [3, 3, 3, 4, 3, 4]
    assert evaluate(1.6) == [3, 3, 3, 3, 4, 4]
    assert evaluate(1.4) == [3, 3, 4, 4, 4, 4]
    assert levels(mark, [("gather", False, 1.6, 130)], (a, b, c)) == [2] * 6


def test_no_label_splicing():
    target = {
        i: (None, None, None, ("seam_equal", False, None, None)) for i in range(2)
    }
    eq = ("seam_equal", False, None, None)
    g = ("gather", True, 1.1, None)
    group = ([0, 1], [[eq, g], [g, eq]], [0, 1], [None, None])
    assert (per_map({0: 0, 1: 1}, target, [group]) == 1).all()
