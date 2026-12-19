from tests.test_plan_evidence_tables import read


def assert_cross(source, prefix):
    scores = {r["method"]: r for r in read(source + "_scores") if r["support"] == "all"}
    pairs = {
        (r["method"], r["control"], r["metric"]): r
        for r in read(source + "_pairs")
        if r["support"] == "all"
    }
    counts = read(prefix + "_counts")
    changes = read(prefix + "_changes")
    intervals = read(prefix + "_intervals")
    assert (len(counts), len(changes), len(intervals)) == (3, 6, 12)
    assert len({(r["method"], r["control"]) for r in counts}) == 3
    for row in counts:
        a, b = row["method"], row["control"]
        x, y = scores[a], scores[b]
        assert row["crossed"] == row["n"] == x["valid"] == y["valid"] == 500
        assert x["matched"] - x["over"] == row["s11"]
        assert y["matched"] - y["over"] == row["s00"]
        assert row["s10"] - row["s00"] == row["gain0"] - row["loss0"]
        assert row["s11"] - row["s01"] == row["gain1"] - row["loss1"]
        assert row["geometry2"] == row["s10"] - row["s00"] + row["s11"] - row["s01"]
        assert (
            row["geometry2"] + row["assignment2"]
            == row["total2"]
            == 2 * (row["s11"] - row["s00"])
        )
        assert row["interaction2"] == 2 * (
            row["s11"] - row["s10"] - row["s01"] + row["s00"]
        )
        assert row["new_cut"] - row["fixed_cut"] == x["t1_fail"] - y["t1_fail"]

        def subset(rows, pair=(a, b)):
            return [r for r in rows if (r["method"], r["control"]) == pair]

        assert {r["direction"] for r in subset(changes)} == {"gain", "loss"}
        for r in subset(changes):
            key = {"gain": "higher", "loss": "lower"}[r["direction"]]
            for k in ("verified", "joint", "complete"):
                assert r[k] == pairs[a, b, k][key]
            assert r["verified"] == sum(
                r[k] for k in ("match_change", "both_same", "both_changed", "uncrossed")
            )
        assert {r["metric"] for r in subset(intervals)} == {
            "geometry",
            "assignment",
            "total",
            "interaction",
        }
        for r in subset(intervals):
            assert r["avg_ppm"] == 1000 * row[r["metric"] + "2"]
            assert r["lo_ppm"] <= r["avg_ppm"] <= r["hi_ppm"]


def test_curve():
    assert_cross("curve_assignment", "curvecross")
