from tests.test_plan_evidence_tables import SIZES, read


def test_all_totals_and_baselines():
    scores = {(r["support"], r["method"]): r for r in read("stitch_total_scores")}
    assert len(scores) == 20
    for a in read("degree_scores"):
        if a["method"] != "weight":
            r = scores[a["support"], a["method"]]
            assert all(a[k] == v for k, v in r.items())
    for tag, n in SIZES.items():
        j, d, f, t = [
            scores[tag, k] for k in ("joint", "degree", "forecast", "reference")
        ]
        for r in (j, d, f, t):
            assert n == r["n"]
            assert (
                r["exact"]
                <= r["oriented"]
                <= r["incidence"]
                <= r["both"]
                <= r["stitches"]
                <= r["valid"]
                <= n
            )
        assert t["stitches"] == t["valid"]
        assert t["changed"] == n - j["stitches"]
        assert f["stitches"] <= d["stitches"] <= f["stitches"] + n - f["valid"]
    pairs = read("stitch_total_pairs")
    assert len(pairs) == 45
    for r in pairs:
        n = SIZES[r["support"]]
        assert n == r["n"] == r["higher"] + r["lower"] + r["tied"]
        a, b = [scores[r["support"], r[k]][r["metric"]] for k in ("method", "control")]
        assert a - b == r["higher"] - r["lower"]
        assert round((a - b) * 1e6 / n) == r["ppm"]
        if r["method"] == "reference":
            assert r["lower"] == 0
