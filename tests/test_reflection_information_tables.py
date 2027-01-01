from itertools import pairwise

from tests.test_degree_forest_tables import records


def test_disclosure_levels_and_order_anchor():
    h = {
        r["group"]: r
        for r in records("reflection_decoder_scores")
        if r["arm"] == "height"
    }
    rows = {(r["group"], r["arm"]): r for r in records("reflection_information_scores")}
    assert len(rows) == 15
    for (g, m), r in rows.items():
        assert r["given_size"] <= r["given_both"] <= r["given"] <= r["declared"]
        assert r["all_sizes"] <= r["covered"] <= r["n"]
        assert r["loss_cases"] == 2 and r["loss_exact"] <= r["loss_order"] <= 2
        assert (
            r["graph"]
            >= r["order"]
            >= r["kind"]
            >= r["side"]
            >= r["full"]
            >= r["exact_full"]
        )
        assert r["order"] >= r["exact"] >= r["exact_full"]
        if m == "height":
            assert all(r[k] == x for k, x in h[g].items())
        if not r["failed"] and m != "height":
            assert r["given_both"] == r["given"]
            if m in ("count", "coupled"):
                assert r["given_size"] == r["given"] and r["all_sizes"] == r["covered"]
    pairs = records("reflection_information_pairs")
    assert len(pairs) == 189
    for r in pairs:
        k = r["metric"]
        a, b = (rows[r["group"], r[j]] for j in ("arm", "control"))
        d = a[k] - b[k]
        assert round(1e6 * d / a["n"]) == r["delta_ppm"]
        if k != "correct":
            assert d == r["up"] - r["down"]
    gates = records("reflection_information_gate")
    assert len(gates) == 4
    for r, (b, a) in zip(
        gates, pairwise(["height", "roster", "shared", "count", "coupled"]), strict=True
    ):
        assert (r["arm"], r["control"]) == (a, b)
        for k, g in (("order", "all"), ("full", "all"), ("novel", "novel")):
            v = "full" if k == "novel" else k
            assert r[k] == rows[g, a][v] - rows[g, b][v]
        assert r["advance"] == int(
            (r["full"] >= 5 or r["novel"] >= 2) and r["order"] >= 0
        )
