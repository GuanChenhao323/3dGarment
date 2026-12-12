import pytest
from solve_protected_projection import plans, solve


def test_median_roles(monkeypatch):
    import solve_protected_projection as s

    monkeypatch.setattr(
        s,
        "expand",
        lambda g, c: [
            ["gather", ("z", 0), ("x", 1), c[0][2]],
            ["seam_equal", ("a", 0), ("b", 0)],
        ],
    )
    grid = [1.1, 1.4, 1.7]
    x = {"index": 0, "prob": [0.1, 0.7, 0.2], "ids": [1, 0]}
    codes = [["gather", 1, 1.11], 0]
    ops, probs = plans(None, codes, [x], grid)
    assert ops[1][3] == 1.4 and codes[0][2] == 1.11 and set(probs) == {1}
    with pytest.raises(ValueError):
        plans(None, codes, [dict(x, ids=[2, 0])], grid)
    with pytest.raises(ValueError):
        plans(None, codes, [], grid)


def test_rejected():
    a = {"rank": 2, "status": "limit"}
    assert solve(a, a, a, [])["paths"] == {}
    with pytest.raises(ValueError):
        solve(a, a, dict(a, rank=3), [])
