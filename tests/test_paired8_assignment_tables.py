"""Verify original T2 totals and the full common-order sweep from published aggregates."""

from tests.test_completed_tables import rows


def test_bounds_and_replays():
    base = {
        r["method"]: r["t2"]
        for r in rows("paired8_generation_scores")
        if r["support"] == "all"
    }
    lookup = {r["method"]: r["t2"] for r in rows("paired8_lookup_scores")}
    expected = {
        "raw": base["geometry_raw"],
        "equal": base["geometry_equal"],
        "procedure": lookup["geometry_procedure"],
        "program": base["program_predicted"],
    }
    first = {r["method"]: r for r in rows("paired8_assignment_enumeration")}
    final = {r["method"]: r for r in rows("paired8_assignment_resolved")}
    assert set(first) == set(final) == set(expected)
    orders = rows("paired8_assignment_orders")
    assert [r["order"] for r in orders] == [
        "original",
        "reverse_pred",
        "reverse_target",
        "reverse_both",
        *[f"shuffle_{i:02d}" for i in range(16)],
    ]
    for k, n in expected.items():
        a, b = first[k], final[k]
        assert a["n"] == b["n"] == b["enumerated"] + a["overflow"] == 500
        assert b["fixed"] + b["variable"] + b["unresolved"] == a["overflow"]
        assert a["observed"] == b["observed"] == orders[0][k] == n
        assert a["low"] <= b["low"] <= n <= b["high"] <= a["high"]
        for r in orders:
            assert r["n"] == 500 and b["low"] <= r[k] <= b["high"]
            assert r[k] - n == r[k + "_gain"] - r[k + "_loss"]
    for k, limits in (("raw", (27, 31)), ("equal", (5, 10)), ("procedure", (-2, 3))):
        delta = [r["program"] - r[k] for r in orders]
        assert (min(delta), max(delta)) == limits
        if k == "procedure":
            assert delta[0] == -1 and delta[2] == 2
            assert (
                sum(x > 0 for x in delta),
                sum(x < 0 for x in delta),
                delta.count(0),
            ) == (11, 4, 5)
