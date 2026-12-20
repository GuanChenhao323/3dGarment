from types import SimpleNamespace

import numpy as np

from experiments.structure.degree_coverage import BONUS, adjusted, classes


def fixture():
    return SimpleNamespace(
        vocab=[[(), (0, 0), (0, 1), (1, 0), (1, 1)], [(), (1, 0)], [(), ((1, 2, 0),)]],
        groups=np.array([0, 0, 0, 0, 0, 1, 1, 2, 2]),
        panels=np.array([True, True, False]),
        offsets=np.array([0, 5, 7, 9]),
    )


def test_degree_distinguishes_absence_and_isolation():
    s = fixture()
    x = classes(s, "degree")
    assert len(set(x[:5])) == 4 and x[2] == x[3] != x[6]
    v = classes(s, "presence")
    assert v[1] == v[2] == v[4] != v[0]


def test_coverage_bonus_stops_on_repeats():
    s = fixture()
    z = np.zeros(9)
    m = classes(s, "degree")
    a = np.array([2, 5, 8])
    c = adjusted(s, m, z, [a])
    assert np.allclose(c, BONUS * np.array([0, 0, 1, 1, 0, 1, 0, 0, 0]))
    b = adjusted(s, m, z, [a, np.array([4, 6, 7])])
    assert np.allclose(b, BONUS * np.array([0, 0, 1, 1, 1, 0, 0, 0, 0]))
    assert not z.any()
