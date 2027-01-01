from tests.test_degree_forest_tables import records


def test_seam_loss_and_refinement_counts():
    table = {(r["scope"], r["mode"]): r for r in records("tied_mesh_diagnosis")}
    assert len(table) == 12
    transfer = {
        r["arm"]: r for r in records("tied_answer_transfer") if r["group"] == "all"
    }
    n = {
        "all": sum(r["joint"] - r["mesh"] for r in transfer.values()),
        "aa": transfer["aa"]["joint"] - transfer["aa"]["mesh"],
        "new_aa": transfer["aa"]["new_parents"] - transfer["aa"]["new_retained"],
    }
    for (g, k), r in table.items():
        std = table[g, "standard"]
        assert r["n"] == n[g] and r["original"] == std["bad"]
        assert r["seam_equal"] + r["gather"] + r["ease"] == r["original"]
        assert r["before_um"] == std["before_um"]
        assert r["retained"] <= r["n"] - r["invalid"]
        assert r["bad"] - r["new"] <= r["original"]
        assert table[g, "program"]["added"] == table[g, "curvature"]["added"]
    assert (
        table["new_aa", "standard"]["before_um"]
        <= 3000
        < table["new_aa", "standard"]["after_um"]
    )
