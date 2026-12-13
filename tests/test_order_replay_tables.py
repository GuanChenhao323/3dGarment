"""Public checks independent of development case files."""

from tests.test_completed_tables import rows


def test_ranks_and_denominators():
    old = {
        (r["support"], r["pool"]): r
        for r in rows("contact_set_ranks")
        if r["input"] == "internal" and r["method"] == "mean"
    }
    for v in rows("order_replay_graphs") + rows("order_replay_mass"):
        b = old[v["support"], v["pool"]]
        if v["method"] == "mean":
            assert b == v
        assert v["n"] == b["n"] and v["valid"] == b["valid"]
        assert v["gain"] + v["loss"] <= v["changed"] <= b["valid"]
        assert 0 <= v["exact"] == b["exact"] + v["gain"] - v["loss"] <= b["any_exact"]


def test_original_and_paired_drawings():
    values = rows("order_replay_drawings")
    lookup = {(v["support"], v["method"], v["rule"]): v for v in values}
    assert len(lookup) == len(values) == 36
    for r in rows("contact_geometry"):
        if r["method"] == "beam":
            assert {**r, "method": "mean"} == lookup["all", "mean", r["rule"]]
    for r in rows("beam_lookup_scores"):
        if r["method"] == "backoff" and r["support"] in ("all", "seen", "unseen"):
            v = lookup[r["support"], "mean", "backoff"]
            assert all(r[k] == x for k, x in v.items() if k not in ("method", "rule"))
    for r in rows("order_replay_moves"):
        a = lookup[r["support"], r["method"], r["rule"]]
        b = lookup[r["support"], r["base"], r["control"]]
        assert r["higher"] + r["lower"] + r["tied"] == a["n"] == b["n"] == r["n"]
        if r["metric"] in ("complete", "verified", "t1_fail"):
            assert (
                r["higher"] - r["lower"]
                == r["total"]
                == a[r["metric"]] - b[r["metric"]]
            )
    for r in rows("order_replay_seams"):
        a = lookup[r["support"], r["method"], r["rule"]]
        b = lookup[r["support"], r["base"], r["control"]]
        assert r["same"] + r["added"] == a["matched"]
        assert r["same"] + r["removed"] == b["matched"]
        assert r["introduced"] + r["bad_both"] + r["added_bad"] == a["over"]
        assert r["repaired"] + r["bad_both"] + r["removed_bad"] == b["over"]
