from tests.test_boundary_beam_reports import read


def test_switch_counts_and_coverage():
    data = read("generator_fallback")
    scores = {(v["subset"], v["strategy"]): v for v in data}
    assert len(scores) == len(data) == 24
    for v in read("generator_room"):
        s, k = v["subset"], v["alternative"]
        base = scores[s, "vector"]
        assert (
            int(v["extra"])
            == int(v["taken"]) + int(v["missed"])
            == sum(int(v[z]) for z in ("incomplete", "cuts", "other"))
        )
        assert int(v["verified_union"]) == int(base["verified"]) + int(v["extra"])
        assert int(v["taken"]) == 0
        for m in ("both_", "cut_"):
            e = scores[s, m + k]
            assert e["verified"] == base["verified"] and e["joint"] == base["joint"]
    assert [
        int(scores["all", k]["direct"])
        for k in ("both_program", "both_geometry", "both_lookup")
    ] == [3, 5, 2]


def test_reconcile_deltas():
    totals = {
        v["strategy"]: v for v in read("generator_fallback") if v["subset"] == "all"
    }
    pairs = read("generator_fallback_pairs")
    assert len(pairs) == 168
    for r in pairs:
        f = r["metric"]
        assert int(r["groups"]) == {"rank": 500, "graph": 325}[r["unit"]]
        delta = int(totals[r["strategy"]][f]) - int(totals[r["control"]][f])
        if f.endswith("_ppm"):
            assert abs(int(r["ppm"]) - delta) <= 1
        else:
            assert int(r["ppm"]) == delta * 2000 and delta == int(r["up"]) - int(
                r["down"]
            )
