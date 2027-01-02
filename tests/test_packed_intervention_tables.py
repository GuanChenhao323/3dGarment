from tests.test_degree_forest_tables import records


def test_interventions_are_nested_and_replay_the_baselines():
    rows = records("packed_intervention_scores")
    t = {(r["group"], r["arm"], r["stage"]): r for r in rows}
    assert len(rows) == len(t) == 36
    for r in records("packed_image_scores"):
        if r["arm"].endswith("_count"):
            q = t[r["group"], r["arm"].removesuffix("_count"), "count"]
            assert all(v == q[k] for k, v in r.items() if k != "arm")
    for (g, a, k), r in t.items():
        n = r["n"]
        assert n == {"all": 500, "unseen": 111, "novel": 42}[g] == r["count"]
        assert (
            r["full"]
            <= r["directed"]
            <= r["kind"]
            <= r["oriented"]
            <= r["sewn_order"]
            <= r["incidence"]
            <= r["both"]
            <= n
        )
        if k in ("cuts", "both", "pairs", "flips"):
            assert r["ordered"] == n and r["ends_ppm"] == 1000000
        if k in ("roles", "both", "pairs", "flips"):
            assert r["stitches"] == n
        if k in ("pairs", "flips"):
            assert r["pair_ppm"] == 1000000 and r["sewn_order"] == n
        if k == "flips":
            assert r["oriented"] == r["exact"] == n and r["signed_pair_ppm"] == 1000000
        if k == "cuts":
            assert r["stitches"] == t[g, a, "count"]["stitches"]
        if k == "roles":
            assert r["ordered"] == t[g, a, "count"]["ordered"]


def test_paired_changes():
    rows = records("packed_intervention_pairs")
    data = records("packed_intervention_scores")
    t = {(r["group"], r["arm"], r["stage"]): r for r in data}
    assert len(rows) == 72
    for p in rows:
        a, b = (t[p["group"], p["arm"], p[k]] for k in ("stage", "control"))
        assert a[p["metric"]] - b[p["metric"]] == p["gain"] - p["loss"]
        assert p["gain"] + p["loss"] <= a["n"]
