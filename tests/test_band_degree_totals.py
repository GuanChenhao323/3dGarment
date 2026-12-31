import numpy as np

from experiments.structure import band_degree_totals as p


def test_absent_is_not_isolated_and_profile_duplicates_do_not_vote():
    x = np.array([[-1, 2], [0, 2], [0, 2]])
    z = np.zeros((1, 2, 4))
    z[0, 0, 0] = 0.01
    a = p.profile_distribution(x, z)
    assert a[2] == 2
    assert p.combine([a])[0] == [[1, 1], [2, 1]]


def test_probabilities_add_across_different_named_vectors_and_odd_halves():
    x = np.array([[1, -1], [-1, 1], [2, 1], [2, 2]])
    a = p.profile_distribution(x, np.zeros((1, 2, 4)))
    b = p.profile_distribution(np.array([[1]]), np.zeros((1, 1, 4)))
    assert p.combine([a, b])[0] == [[2, 1], [3, 2]]


def test_constrained_cover_uses_counts_once_per_stitch():
    k = [("a",), ("b",), ("a", "a"), ("a", "b")]
    v = [
        [(), (1, 1, 0), (1, 0, 0)],
        [(), (1, 0, 0)],
        [(), ((0, 1, 0),)],
        [(), ((0, 0, 0),)],
    ]
    s = p.dec.Search(k, v)
    t = p.constrain(s)
    z = np.zeros(len(s.ind))
    for pair, used in [([1, 1], [1, 0, 1, 0]), ([2, 1], [2, 1, 0, 1])]:
        t.lo[-2:] = t.hi[-2:] = pair
        ids, err = t.next_plan(z, np.empty((0, len(z))), 0.0)
        assert not err and (ids - s.offsets[:-1]).tolist() == used
    t.lo[-2:] = t.hi[-2:] = [1, 2]
    assert t.next_plan(z, np.empty((0, len(z))), 0.0) == (None, "exhausted")
