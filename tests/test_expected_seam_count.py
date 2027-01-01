import numpy as np

from experiments.structure.expected_seam_count import pred, restrict


def test_count_keeps_the_cover_constraints():
    keys = [("a",), ("b",), ("a", "b")]
    s = pred.dec.Search(
        keys,
        [
            [(), (1, 0, 0), (1, 1, 0)],
            [(), (1, 0, 0), (1, 1, 0)],
            [(), ((0, 0, 0),), ((0, 0, 0), (1, 1, 0))],
        ],
    )
    f, b = s.costs(np.array([0, 1, 4] * 3))
    for count in (1, 2):
        d = restrict(s, count)
        ids, error = d.next_plan(f, np.empty((0, len(f))), 0.0)
        assert not error and d.unpack(ids, f, b)["picks"] == [count] * 3
    assert np.isinf(s.hi[s.start - 1])
    assert restrict(s, 3).next_plan(f, np.empty((0, len(f))), 0.0)[1] == "exhausted"
