import numpy as np
from joint_occurrences import align, choose, curve


def test_joint_requires_same_design():
    rows = np.array([[[h, i, 0, 0, 1, 2] for i in range(3)] for h in range(2)], float)
    rows[0, 0, 4:] = rows[1, 1, 4:] = [1.4, 1.5]
    rows[0, 1, 4:] = rows[1, 0, 4:] = [1, 1.1]
    rows[:, 2, 4:] = [1.7, 1.8]
    args = rows, [0, 0], 1, 2, 1.45, np.full((3, 3), 1 / 3)
    assert np.allclose(curve(*args, True)[1], 1.75)
    assert np.allclose(curve(*args, False)[1], 1.45)
    rows[1, 2, 2] = 1
    assert curve(*args, True) is None


def test_common_ids_and_empty_fallback():
    obs = {
        h: np.array([[h, i, 0, 1, 1, 1] for i in xs])
        for h, xs in enumerate([[2, 1, 3], [4, 3, 1], [7]])
    }
    ids, rows = align([0, 1], obs)
    assert list(ids) == [1, 3] and (rows[:, :, 1] == ids).all()
    ids, rows = align([0, 1, 2], obs)
    assert not len(ids)
    old = [[0, 1]] * 3
    block = {
        "members": [0, 1, 2],
        "states": [[0] * 3],
        "choices": {"tied": old, "independent": old},
    }
    r = choose(block, rows, np.empty((3, 0)), {(h, 0): ("", 1, 1, 1) for h in obs})
    assert r["fallback"] == r["fixed_fallback"] == r["sum_fallback"] == 1
    assert all(c == old for c in r["choices"].values())
