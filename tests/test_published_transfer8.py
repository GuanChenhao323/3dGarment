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


def test_selected_failures_and_edits():
    precision = read("conversion_precision")
    assert len(precision) == 18
    for r in precision:
        assert r["n"] == "2"
        assert int(r["lost"]) <= int(r["bad"])
        assert int(r["above_epsilon"]) <= int(r["bad"])
        if r["stage"] == "analytic":
            assert r["bad"] == "0"
    scores = {(r["support"], r["arm"]): r for r in read("transfer_edit_scores")}
    for r in scores.values():
        assert r["scheduled"] == "500" and int(r["n"]) <= 14
        assert int(r["retained"]) <= min(int(r[k]) for k in ("analytic", "mesh", "dxf"))
        assert int(r["max_motion_um"]) <= 10000
    for r in read("transfer_edit_pairs"):
        k = r["support"]
        a = scores[k, "emitted"]
        b = scores[k, r["vs"]]
        assert int(a[r["metric"]]) == int(r["both"]) + int(r["gain"])
        assert int(b[r["metric"]]) == int(r["both"]) + int(r["loss"])
        assert sum(int(r[y]) for y in ("both", "gain", "loss", "neither")) == int(
            a["n"]
        )


def test_shared_assembly_controls():
    rows = read("transfer_assembly")
    assert [r["arm"] for r in rows] == ["parent", "procedure", "edited", "reference"]
    for r in rows:
        if r["ran"] == "1":
            assert int(r["frames"]) == 240
            assert int(r["seam_mean_um"]) <= int(r["seam_max_um"])
            assert 0 <= int(r["inside"]) <= int(r["vertices"])
        else:
            assert r["frames"] == "-1"
