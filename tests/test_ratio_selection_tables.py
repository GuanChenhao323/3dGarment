"""Verify that own-seam guarantees are separate from independent grading."""

from tests.test_completed_tables import rows, table


def test_selector_counts_and_frozen_support():
    t = table("ratio_selection", 54)
    old = table("allocation_capacity", 30)
    baseline = table("allocations", 24)
    slot = table("ratio_second_choice", 2)
    for (tag, m, _), r in t.items():
        a = old[tag, "receiver", ""]
        b = baseline[tag, "receiver", ""]
        assert r["n"] == a["n"] == b["n"]
        assert r["over"] == a["over"] - r["fixed"] + r["harmed"]
        assert r["own_bad"] == a["own_bad"] - r["own_fixed"] + r["own_harmed"]
        assert r["verified"] == b["verified"] + r["verified_gain"] - r["verified_loss"]
        assert (
            r["joint_possible"]
            == a["joint_possible"] + r["joint_gain"] - r["joint_loss"]
        )
        assert r["used"] <= b["active"]
        assert r["more"] + r["less"] <= r["used"]
        assert r["verified_gain"] + r["verified_loss"] <= r["used"]
        if m.endswith(("_mass", "_subset")):
            assert r["own_harmed"] == 0
        if m.endswith("_count"):
            assert r["own_bad"] <= a["own_bad"]
        if m.endswith("_second") and tag == "total":
            z = slot[tag, m.split("_")[0], ""]
            for k in ("verified", "over", "own_bad", "joint_possible", "hits"):
                assert r[k] == z[k + "_second"]
        if m == "median":
            assert not r["used"]
            assert all(
                r[k] == a[k] for k in ("hits", "both", "both_pass", "joint_possible")
            )


def test_rematch():
    scores = table("ratio_selection", 54)
    remap = table("ratio_rematch", 12)
    old = table("allocations", 24)
    diffs = rows("ratio_selection_pairs")
    assert len(diffs) == 84
    for key, row in remap.items():
        assert row["verified"] == scores[key]["verified"] <= row["t2"]
        if row["method"] == "median":
            assert all(
                row[k] == old[key[0], "receiver", ""][k] for k in row if k != "method"
            )
    for d in diffs:
        tag, k, n = d["support"], d["metric"], d["n"]
        assert d["higher"] + d["lower"] + d["tied"] == n
        t = remap if k in remap[tag, "median", ""] else scores
        delta = t[tag, d["method"], ""][k] - t[tag, d["control"], ""][k]
        if k.endswith("_ppm"):
            assert abs(delta - d["ppm"]) <= 1
        else:
            assert abs(delta * 1e6 / n - d["ppm"]) <= 0.501
