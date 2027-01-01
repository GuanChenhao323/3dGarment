from tests.test_degree_forest_tables import records


def test_panel_library_nesting():
    t = records("panel_bank_support")
    u = {(r["group"], r["source"]): r for r in t}
    assert len(u) == len(t) == 12
    for (g, s), r in u.items():
        assert r["joint"] <= min(r["vectors"], r["separate"])
        assert max(r["vectors"], r["separate"]) <= r["roles"] <= r["n"]
        assert r["vectors"] - r["joint"] == r["conflict"]
        assert r["separate"] - r["joint"] == r["added"]
        assert r["no_vector"] >= r["absent"] >= r["n"] - r["roles"]
        assert r["no_value"] <= r["seams"]
        for k in ("roles", "separate", "joint", "vectors"):
            assert r[k] <= u[g, "all"][k]
        for k in ("absent", "no_vector", "no_value"):
            assert r[k] >= u[g, "all"][k]
        if g == "unseen":
            for k, v in r.items():
                if isinstance(v, int):
                    assert v == u["familiar_graph", s][k] + u["novel", s][k]
    for r in records("proposal_panel_pool"):
        assert u[r["group"], "all"]["panels"] == r["panels"]
    assert u["all", "all"]["seams"] == 14266
