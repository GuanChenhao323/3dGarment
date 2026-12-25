from experiments.structure import grade_connected_blocks as m


def test_replay():
    def ring(n):
        return m.sf.encode(
            [4] * n, [(4 * i + 1, 4 * ((i + 1) % n), i % 2) for i in range(n)]
        )

    a, b = ring(6), ring(8)
    for mode in ("serial", "two"):
        z = m.blocks.proposals(a, [(1, b)], mode)
        assert z["items"]
        for item in z["items"]:
            d = m.rebuild(a, b, item["edit"], mode)
            assert m.blocks.layout(m.sf.split(item["actions"])) == d
            graph = m.blocks.incidence(d)
            assert m.score(graph, graph) == [1] * 6


def test_retention_and_distinct():
    r = {
        "outputs": {"k": {"scores": [[1, 1, 1, 1, 0, 0], [1] * 6]}},
        "baseline": [0, 1, 0, 0, 0, 0],
        "distinct": 0,
    }
    a = m.summary(r, "k", 1)
    assert a["new_graph"] and not a["outside"]
    assert m.summary(r, "k", 4)["outside"]
    r.update(baseline=[1] * 6, distinct=1)
    assert not m.summary(r, "k", 4)["outside"]
    assert not m.summary(r, "k", 4)["new_exact"]


def test_decision():
    t = {("novel", k, 64): {"sewn": 8} for k in ("serial", "shift_two")}
    t["novel", "two", 64] = {"sewn": 11, "outside": 2}
    for k in ("serial", "two"):
        t["unseen", k, 64] = {"exact": 10}
    assert m.decision(t)["rank_lists"]
    t["novel", "shift_two", 64]["sewn"] = 9
    assert not m.decision(t)["rank_lists"]
