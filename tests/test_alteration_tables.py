from tests.test_completed_tables import rows


def test_alteration_counts():
    tab = rows("alterations")
    index = {(r["support"], r["arm"]): r for r in tab}
    assert len(index) == len(tab) == 35
    for (s, m), r in index.items():
        assert r["designs"] == 111
        assert r["requests"] == r["same_panel"] + r["linkage"] + r["cut"] + r["ok"]
        assert r["retained"] + r["missed"] == r["feasible"] <= r["ok"]
        assert r["unsafe_t2_only"] <= r["unsafe"] <= r["ok"] - r["feasible"]
        assert r["any_unsafe"] <= r["unsafe"]
        assert r["any_retained"] <= r["retained"]
        if s == "all":
            assert r["requests"] == 2 * 1926
            for k in ("requests", "ok", "retained", "unsafe", "feasible"):
                assert r[k] == sum(
                    index[t, m][k]
                    for t in ("seam_equal", "donor", "receiver", "gather")
                )
        if m == "always":
            assert r["retained"] + r["unsafe"] == r["ok"]
        if m == "reference":
            assert not r["missed"] and r["unsafe"] == r["unsafe_t2_only"]


def test_alteration_effects():
    seq = rows("alteration_pairs")
    assert len(seq) == 60
    index = {(r["support"], r["arm"]): r for r in rows("alterations")}
    for r in seq:
        s, k = r["support"], r["metric"]
        assert r["delta"] == index[s, r["arm"]][k] - index[s, r["base"]][k]
        assert r["mean_micro"] == round(r["delta"] * 1e6 / 111)
        assert r["increased"] + r["decreased"] <= 111
