import csv
from pathlib import Path


def read(name):
    with (Path(__file__).parents[1] / "reports" / (name + ".csv")).open(
        encoding="ascii"
    ) as f:
        return list(csv.DictReader(f))


def test_development_counts_and_denominators():
    raw = {
        r["method"]: r
        for r in read("paired8_generation_scores")
        if r["support"] == "all"
    }
    old = {r["method"]: r for r in read("paired8_lookup_scores")}
    v = read("conversion_scores")
    assert len(v) == 7
    for r in v:
        arm = r["arm"]
        baseline = raw[arm] if arm.endswith("_raw") else old[arm]
        assert r["n"] == baseline["n"] == "500"
        assert r["verified"] == baseline["verified"]
        if arm in old:
            assert r["joint"] == baseline["joint"]
            assert (
                0
                <= int(r["retained_joint"])
                <= min(int(r["retained"]), int(r["joint"]))
            )
        else:
            assert r["joint"] == r["retained_joint"] == "-1"
        assert int(r["retained"]) <= min(int(r["dxf"]), int(r["mesh"]))


def test_every_stage_and_pair():
    counts = {r["arm"]: r for r in read("conversion_scores")}
    v = read("conversion_losses")
    assert len(v) == 14
    for r in v:
        s = counts[r["arm"]]
        assert (
            int(r["eligible"])
            == int(s["verified"])
            == int(s[r["stage"]]) + int(r["invalid"]) + int(r["lost"])
        )
        for metric, field in (("seams", "total"), ("bad", "bad")):
            assert int(r[metric]) == sum(
                int(r[k + "_" + field]) for k in ("gather", "ease", "seam_equal")
            )
    for r in read("conversion_pairs"):
        a, b = counts[r["arm"]], counts[r["vs"]]
        assert sum(int(r[k]) for k in ("both", "gain", "loss", "neither")) == 500
        assert int(a[r["metric"]]) == int(r["both"]) + int(r["gain"])
        assert int(b[r["metric"]]) == int(r["both"]) + int(r["loss"])
