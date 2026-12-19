from tests.test_plan_evidence_tables import read


def test_original_and_paired_counts():
    groups = {"all": 500, "unseen": 111, "novel": 42}
    methods = {"base_typed", "fine", "coarse", "rotate"}
    tables = {}
    for key in ("scores", "rosters"):
        data = read("spatial_" + key)
        table = {(r["support"], r["method"]): r for r in data}
        assert len(data) == len(table) == 12
        assert set(table) == {(tag, m) for tag in groups for m in methods}
        for r in read("seamgate_" + key):
            if r["method"] == "base_typed":
                assert table[r["support"], r["method"]] == r
        tables[key] = table
    for k, s in tables["scores"].items():
        r = tables["rosters"][k]
        assert s["n"] == r["n"] == groups[k[0]] == s["valid"] + r["failed"]
        assert (
            s["valid"]
            >= s["both"]
            >= s["incidence"]
            >= s["oriented"]
            >= s["kind"]
            >= s["donor"]
            >= s["full"]
        )
        assert s["oriented"] >= s["exact"]
        assert r["local"] + r["fixed_set"] == r["final"] + r["lost_set"]
        assert r["missing"] - r["restored"] + r["dropped"] == r["after_missing"]
        assert r["extra"] - r["removed"] + r["inserted"] == r["after_extra"]
        assert (
            r["wrong_graph_right_names"] + r["wrong_graph_wrong_names"] + s["incidence"]
            == r["n"]
        )
        assert r["final"] <= s["panels"]
        assert r["target"] == tables["rosters"][k[0], "base_typed"]["target"]
    effects = read("spatial_effects")
    assert (
        len(effects)
        == len(
            {(x["support"], x["method"], x["control"], x["metric"]) for x in effects}
        )
        == 156
    )
    for row in effects:
        t, k = row["support"], row["metric"]
        assert row["better"] + row["worse"] <= row["n"] == groups[t]
        table = (
            tables["scores"] if k in tables["scores"][t, "fine"] else tables["rosters"]
        )
        sign = -1 if k.endswith(("missing", "extra")) else 1
        assert (
            sign * (table[t, row["method"]][k] - table[t, row["control"]][k])
            == row["gain"] - row["loss"]
        )
        if sign == 1:
            assert row["gain"] == row["better"] and row["loss"] == row["worse"]
        else:
            assert row["gain"] >= row["better"] and row["loss"] >= row["worse"]
