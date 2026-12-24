import numpy as np
import pytest

from experiments.structure import count_frontier as m


def test_exact_sparse_and_ties():
    costs = {1: 3, 4: 0, 6: 1, 10: 3, 12: 9}

    def query(a, b, lower):
        opts = [(c, n) for n, c in costs.items() if a <= n <= b]
        if not opts:
            return None, "exhausted"
        c, n = min(opts)
        return (n, c, n), None

    selected, h, status = m.distinct((4, 0, 4), query, 12, 7)
    assert [x[0] for x in selected] == [4, 6, 1, 10, 12]
    assert status == "exhausted"
    m.verify(selected, h, selected)
    with pytest.raises(ValueError):
        m.verify(selected, h, [(8, 1, 8)])


def test_limit_keeps_prefix():
    def query(a, b, lower):
        return ((1, 2, None), None) if a == 1 else (None, "node_limit")

    r, h, status = m.distinct((3, 1, None), query, 6)
    assert len(r) == 1 and len(h) == 2 and status == "node_limit"
    with pytest.raises(ValueError):
        m.distinct((3, 1, None), lambda a, b, c: ((3, 1, None), None))


def test_exact_cover_intervals():
    masks = [()] + [tuple([1] * n + [0] * (5 - n)) for n in range(1, 6)]
    links = [tuple((j, j, 1) for j in range(n)) for n in range(6)]
    s = m.dc.Search([("a",), ("b",), ("a", "b")], [masks, masks, links])
    z = np.tile([-10, -3, -5, 0, -1, -4], 3)
    fine, broad = s.costs(z)
    initial = [s.unpack(s.offsets[:-1] + i, fine, broad) for i in (3, 4, 1, 5)]
    r, h, status = m.generate(s, z, initial)
    assert [x[0] for x in r] == [3, 4, 1, 5]
    assert status == "width" and len(h) <= 6
    assert s.lo[s.start - 1] == 1 and np.isinf(s.hi[s.start - 1])
