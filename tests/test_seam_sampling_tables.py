from tests.test_completed_tables import rows, table


def test_locked_drawings_and_budget():
    t = table("seam_sampling", 18)
    g = table("common_start", 48)
    for (tag, method, _), r in t.items():
        z = g[tag, "separate", ""]
        assert all(r[k] == z[k] for k in ("valid", "matched", "verified", "n"))
        assert r["prev"] == z["over"]
        assert r["failed"] == 0
        assert r["bad"] == r["prev"] + r["new"] - r["fixed"]
        assert 0 <= r["retained"] <= r["verified"]
        assert r["segments"] - r["added"] == t[tag, "standard", ""]["segments"]
        if method == "program":
            assert r["added"] == t[tag, "curvature", ""]["added"]
            assert r["own_new"] <= t[tag, "standard", ""]["own_new"]
    for row in rows("seam_sampling_pairs"):
        tag, m, k = row["support"], row["control"], row["metric"]
        assert row["sum"] == t[tag, "program", ""][k] - t[tag, m, ""][k]
        assert row["higher"] + row["lower"] <= row["n"]


def test_edits():
    old = {(r["subset"], r["method"]): r for r in rows("gain_assembly")}
    trials = {
        (r["subset"], r["policy"], r["method"]): r for r in rows("seam_sampling_edits")
    }
    assert len(trials) == 27
    for (sub, m), z in old.items():
        assert trials[sub, m, "standard"]["bad"] == z["mesh_bad"]
        for method in ("standard", "program", "curvature"):
            assert trials[sub, m, method]["prev"] == z["bad"]
            assert trials[sub, m, method]["failed"] == 0
        assert (
            trials[sub, m, "program"]["added"] == trials[sub, m, "curvature"]["added"]
        )


def test_sampling_attribution():
    t = table("seam_sampling", 18)
    for r in rows("seam_sampling_roles"):
        tag = r["support"]
        z = t[tag, "program", ""]
        old = t[tag, "standard", ""]
        assert (
            r["program_plain"] + r["program_gather"] == r["program_added"] == z["added"]
        )
        assert r["program_new"] == z["new"] and r["program_retained"] == z["retained"]
        assert (
            r["saved_equal"] + r["saved_ease"] + r["saved_gather"] - r["program_lost"]
            == old["new"] - z["new"]
        )
        assert r["equal_wins"] + r["program_wins"] <= r["valid"] - r["same"]
        if r["equal_wins"] + r["program_wins"] == 0:
            assert r["equal_new"] == r["program_new"]
