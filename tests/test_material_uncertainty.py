from tests.test_plan_evidence_tables import read


def test_material_probability_descriptions():
    bands = read("mcheck_bands")
    assert len(bands) == 12
    scores = {r["method"]: r for r in read("mcount_scores")}
    a, b = scores["declared"], scores["median"]

    def total(key, group):
        return sum(r[key] for r in bands if r["support"] == group)

    assert total("n", "all") == a["matched"]
    assert total("actual", "all") == a["gathers"]
    assert total("declared", "all") == a["proposed_matched"]
    assert total("median", "all") == b["proposed_matched"]
    assert (
        total("actual", "removed") - total("actual", "added") == b["hits"] - a["hits"]
    )
    assert total("n", "removed") + total("n", "added") == next(
        x["matched"] for x in read("mstage_lengths") if x["support"] == "presence"
    )
    for r in bands:
        assert (
            r["lower_pct"] * r["n"] * 10
            <= r["predicted_milli"]
            <= r["upper_pct"] * r["n"] * 10
        )
        assert 0 <= r["actual"] <= r["n"]
    hi = next(r for r in bands if r["support"] == "removed" and r["lower_pct"] == 90)
    assert (hi["n"], hi["actual"]) == (42, 40)


def test_material_sensitivity():
    totals = {}
    for z in read("mstage_lengths"):
        if z["support"] in ("all", "gather"):
            key = z["stage"] + ("_gather" if z["support"] == "gather" else "")
            totals[z["method"], key] = z["passed"]
    for d in read("mstage_designs"):
        totals[d["method"], d["stage"] + "_full"] = d["full"]
    for r in read("mcount_scores"):
        for name, key in (
            ("ideal", "good"),
            ("ideal_gather", "gather"),
            ("ideal_full", "full"),
            ("site", "hits"),
            ("donor", "donor"),
            ("proposed", "proposed"),
        ):
            assert totals.setdefault((r["method"], name), r[key]) == r[key]
    intervals = read("mcheck_clusters")
    assert len(intervals) == 42
    for x in intervals:
        assert x["groups"] == 325 and x["n"] == 500
        assert (
            x["net"]
            == totals[x["method"], x["metric"]] - totals[x["control"], x["metric"]]
        )
        assert x["net"] * 2000 == x["delta_ppm"]
        assert x["lo_ppm"] <= x["hi_ppm"]
