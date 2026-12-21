import numpy as np

from experiments.structure import select_contact_graph as s
from tests.test_recombine_contacts import graphs


def test_direct_regression_matches_sparse_votes():
    src = graphs()
    n = len(src)
    train = [s.x.unpack(g) for g in src]
    x = np.arange((n + 2) * 6, dtype=float).reshape(n + 2, 6) / 8
    k = s.x.kernel(x, 2)
    fit = s.regress(k, n, train)

    def field(v, t):
        return {key: a for task, key, a in s.tokens(*v) if task == t}

    def delta(v, c, t):
        a, b = field(v, t), field(c, t)
        return sum(int(a.get(k) == b[k]) - int(k not in a) for k in b)

    for g in src:
        y = np.array([[delta(v, s.x.unpack(g), t) for t in range(3)] for v in train])
        value = s.x.ridge(k, n, np.arange(n), y)
        assert np.allclose(value, [s.score(g, fit, i) for i in range(2)])
    assert len(s.tokens(*train[2])) == len(train[2][0]) * 3 + len(train[2][1])
