import numpy as np

from experiments.structure.incident_witness import assign, cost, mark


def test_component_assignment_is_global():
    assert assign(
        np.array([[[1, 0], [0, 1]], [[0, np.inf], [0, np.inf]], [[0, 2], [1, 7]]])
    ) == [0, None, 3]


def test_cannot_splice_vectors_or_swap_donors():
    m = {1: 1, 2: 2}
    b = {k: (None, None, None, ("gather", True, 1.5, 150.0)) for k in m}
    a = [mark(("gather", 0, v)) for v in (1.5, 1.8)]
    x = np.array([[1.5, 1.8], [1.8, 1.5]])
    y = np.vstack([x, [1.5, 1.5]])

    def run(v, alt=()):
        return cost(m, b, [([1, 2], (a, a[::-1], a), v, alt)]).tolist()

    assert run((x, x, x), [(a, (x, x, y))]) == [1, np.inf, np.inf, np.inf, 1]
    assert run((x, x, y)) == [1, np.inf, np.inf, 1, 1]
    a[0] = mark(("gather", 1, 1.5))
    assert run((x, x, y)) == [np.inf] * 5
