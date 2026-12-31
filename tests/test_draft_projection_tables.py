from tests.test_degree_forest_tables import records


def test_projection_integrity():
    rows = records("draft_projection_scores")
    data = {(r["group"], r["arm"]): r for r in rows}
    assert len(data) == 28
    for r in rows:
        assert (
            r["n"]
            == {"all": 500, "unseen": 111, "novel": 42, "novel_signed": 6}[r["group"]]
        )
        assert r["peak_um"] <= 10000
        assert r["joint"] <= min(r["full_rule"], r["self_pass"], r["verified"])
        assert r["complete"] == data[r["group"], "raw"]["complete"]
        assert r["strict"] <= r["t2"]
    for r in records("count_transfer_scores"):
        if (r["group"], r["arm"]) in data:
            assert data[r["group"], r["arm"]] == r
    for r in records("draft_projection_pairs"):
        x, y = (data[r["group"], r[a]] for a in ("arm", "control"))
        m = r["metric"]
        if m.endswith("_ppm"):
            assert abs(x[m] - y[m] - r["delta"]) <= 1
        else:
            assert x[m] - y[m] == r["higher"] - r["lower"]
            assert round(1e6 * (x[m] - y[m]) / x["n"]) == r["delta"]


def test_transition_accounting():
    roles = {(r["group"], r["arm"]): r for r in records("draft_roles_scores")}
    scores = {(r["group"], r["arm"]): r for r in records("draft_projection_scores")}
    cap = {r["group"]: r for r in records("receiver_choice_support")}
    rows = records("draft_projection_transitions")
    assert len(rows) == 48
    for (g, k), v in roles.items():
        if not k.startswith("fused_"):
            continue
        t = {r["status"]: r for r in rows if (r["group"], r["arm"]) == (g, k)}
        assert set(t) == {"both", "neither", "gain", "loss"}
        assert sum(r["n"] for r in t.values()) == v["n"]
        for prefix, arm, a, change in (
            ("", k, k, "gain"),
            ("old_", "height", "predicted", "loss"),
        ):
            assert t[change]["n"] + t["both"]["n"] == roles[g, arm]["donor"]
            for m in ("program", "exact_program", "exact_donor"):
                assert sum(r[prefix + m] for r in t.values()) == roles[g, arm][m]
            for m in ("joint", "t2", "verified", "full_rule", "self_pass"):
                assert sum(r[prefix + m] for r in t.values()) == scores[g, a][m]
            for r in t.values():
                assert r[prefix + "program"] <= r[prefix + "signed"] <= r["n"]
                assert (
                    r[prefix + "exact_program"]
                    <= r[prefix + "exact"]
                    <= r[prefix + "exact_donor"]
                )
                assert r[prefix + "exact"] <= r[prefix + "signed"]
                if r["status"] in ("neither", "gain" if prefix else "loss"):
                    assert r[prefix + "signed"] == 0
        for r in t.values():
            for m in ("joint", "t2", "verified"):
                assert r[m] - r["old_" + m] == r[m + "_gain"] - r[m + "_loss"]
        if g in cap:
            for m in ("signed", "exact"):
                assert sum(r["old_" + m] for r in t.values()) == cap[g][m]
