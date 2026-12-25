from experiments.structure import layout_count_bound as study


def row(n, ok, hit):
    return {"count": n, "order": ok, "hits": {"reader": hit}}


def test_bound_ignores_wrong_orders_and_handles_zero():
    assert study.bound([row(0, 1, 1), row(1, 0, 0), row(1, 0, 0)]) == 1
    assert study.bound([row(0, 0, 0)]) == 0
    assert study.bound([row(n, 1, 0) for n in (0, 1, 1, 2, 2)]) == 2


def test_delete_a_whole_stream():
    groups = [[row(k, 1, 1) for k in range(4)], [row(0, 1, 0)], [row(1, 0, 0)]]
    z, bins = study.summary(groups, "all", "reader")
    assert (z["net"], z["max"], z["min_without_one"]) == (2, 3, -1)
    assert [r["net"] for r in bins] == [-1, 0, 3]
    assert z["bound"] == 2 and z["n"] == 6
