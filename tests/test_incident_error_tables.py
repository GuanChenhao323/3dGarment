from tests.test_degree_forest_tables import records


def test_minimum_error_witnesses_recover_reader_passes():
    h = {(r["group"], r["method"]): r for r in records("layout_reader_scores")}
    stats = records("incident_errors_scores")
    classes = records("incident_errors_confusion")
    assert len(stats) == 6 and len(classes) == 54
    for r in stats:
        key = r["group"], r["arm"]
        z = h[key]
        assert (
            r["n"] == z["designs"]
            and r["side"] == z["side"]
            and r["full"] == z["signed"]
        )
        assert r["order"] == {"all": 323, "unseen": 32, "novel": 6}[r["group"]]
        assert (
            r["one_seam"]
            <= r["one_pair"]
            <= r["common"]
            <= r["connected"]
            <= r["order"] - r["side"]
        )
        assert r["seams"] >= r["bad"] + r["amount"]
        assert r["bad"] == r["self"] + r["single"] + r["parallel"] >= r["pairs"]
        rows = [q for q in classes if (q["group"], q["arm"]) == key]
        assert sum(u["count"] for u in rows) == r["bad"]
        assert sum(u["count"] for u in rows if u["pred"] == u["target"]) == r["donor"]
