from tests.test_degree_forest_tables import records


def test_edit_support_decomposition():
    rows = records("edit_address_capacity")
    orig = {
        (r["endpoint"], r["method"]): r
        for r in records("query_gather_response")
        if r["scope"] == "all"
    }
    t = {(r["endpoint"], r["group"], r["scope"], r["stage"]): r for r in rows}
    assert len(t) == len(rows) == 112
    for endpoint in ("ratio", "physical"):
        a = orig[endpoint, "tied"]
        b = orig[endpoint, "all"]
        for group in ("unseen", "novel"):
            for scope in ("active", "all"):
                r = {
                    k: v
                    for (m, g, s, k), v in t.items()
                    if (m, g, s) == (endpoint, group, scope)
                }
                v = r["variable"]
                assert v["full"] == sum(
                    r[k]["full"] for k in ("tied", "filtering", "inactive_available")
                )
                assert (
                    r["active"]["full"]
                    == v["full"]
                    - r["inactive_available"]["full"]
                    + r["active_unavailable"]["full"]
                )
                assert r["possible"]["full"] >= max(v["full"], r["active"]["full"])
                f = e = 0
                for stage in (
                    "variable",
                    "gather",
                    "direction",
                    "pair",
                    "endpoints",
                    "slots",
                    "panels",
                ):
                    d = r[stage]
                    assert (
                        0 <= d["first"] == d["full"] - f
                        and e <= d["available"] <= d["responses"]
                    )
                    f, e = d["full"], d["available"]
                assert r["pair"]["full"] <= r["adjacency"]["full"] <= f
                if group == "unseen":
                    assert r["tied"]["full"] == a["exact"]
                    assert r["active"]["full"] == a["active"]
                    if scope == "active":
                        assert v["full"] == b["active"] - b["missed"]
                        assert v["available"] == b["active"] + b["recovered"]
                    else:
                        assert (
                            v["edits"] == a["responding"]
                            and v["responses"] == a["responses"]
                        )
