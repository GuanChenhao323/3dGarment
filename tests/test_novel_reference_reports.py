"""Cross-check the fixed 3 mm audit and the two reference partitions."""

from tests.test_plan_evidence_tables import read


def test_sources():
    rows = read("novel_reference")
    a = rows[0]
    assert a["kind"] == "all" and len(rows) == 4
    for key in a.keys() - {"kind"}:
        assert a[key] == sum(r[key] for r in rows[1:])
    for r in rows:
        assert r["stored"] + r["introduced"] - r["cleared"] == r["decoded"] == r["anon"]
        assert r["renamed"] == 0
        assert 0 <= r["shared"] <= min(r["anon"], r["generated"])
    b = next(
        x
        for x in read("novel_realization")
        if x["arm"] == "coupled_declared" and x["stage"] == "final"
    )
    assert a["n"] == b["seams"] and a["anon"] == b["target_bad"]
    assert a["generated"] == b["bad_address"]
    for basis in ("stored", "anonymous"):
        sub = [x for x in read("novel_reference_groups") if x["basis"] == basis]
        assert sorted(x["clean"] for x in sub) == [0, 1]
        for key in ("n", "address", "address_cut", "joint", "complete", "t1_fail"):
            assert sum(x[key] for x in sub) == b[key]
        if basis == "anonymous":
            assert sum(x["n"] * x["clean"] for x in sub) == b["target_ok"]
