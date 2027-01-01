import numpy as np
import pytest

from experiments.structure.forced_panel_groups import pred, restrict, solve


def test_force_only_panels_preserves_original_feasible_set_elsewhere():
    keys = [("a",), ("b",), ("a", "b"), ("c",), ("d",), ("c", "d")]
    s = pred.dec.Search(
        keys,
        [
            [(), (1, 0, 0), (0, 1, 0)],
            [(), (1, 0, 0)],
            [(), ((0, 0, 0),)],
            [(), (1, 0, 0)],
            [(), (1, 0, 0)],
            [(), ((0, 0, 0),)],
        ],
    )
    f, b = s.costs(np.array([20, 0, 3, 9, 0, 0, -2, 0, 1, 0, 2, 0, 1]))
    before = s.A.copy()
    assert solve(s, [0, 1], f, b)["picks"] == [1] * 6
    assert solve(s, [3, 4], f, b)["picks"] == [0] * 3 + [1] * 3
    assert s.A.shape == before.shape and (s.A != before).nnz == 0
    for bad in ([0, 0], [0, 2], [1], [-1, 0]):
        with pytest.raises(ValueError):
            restrict(s, bad)


def test_impossible_group_is_a_recorded_failure():
    s = pred.dec.Search(
        [("a",), ("b",), ("a", "b")],
        [[(), (0, 1, 0)], [(), (1, 0, 0)], [(), ((0, 0, 0),)]],
    )
    assert solve(s, [0, 1], *s.costs(np.zeros(6))) == {"failure": "exhausted"}
