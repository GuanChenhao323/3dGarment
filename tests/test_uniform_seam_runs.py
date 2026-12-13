from math import isclose

from uniform_seam_runs import oriented_ratio, redistribute


def test_conservation():
    u = (("a", 0), ("b", 1))
    v = (("a", 1), ("b", 0))
    before = {u: ["seam_equal", *u], v: ["gather", *v, 1.5]}
    out = redistribute([u, v], before, lambda e: 60 if e in u else 40)
    assert out[u][3] == out[v][3]
    assert isclose(out[u][3], 108 / 92)
    for k in (u, v):
        assert isclose(oriented_ratio(k, out[k]), 108 / 92)
    assert redistribute([v, u], out, lambda _: 1) == out
    assert redistribute([u], before, lambda _: 1)[u] == before[u]


def test_cancellation():
    u = (("a", 0), ("b", 1))
    v = (("a", 1), ("b", 0))
    split = {u: ["gather", *u, 1.25], v: ["gather", v[1], v[0], 1.25]}
    assert all(
        op[0] == "seam_equal"
        for op in redistribute([u, v], split, lambda _: 1).values()
    )
    pooled = redistribute([u, v], split, lambda e: 2 if e in v else 1)
    assert all(op[1][0] == "b" and 1 < op[3] < 1.1 for op in pooled.values())
