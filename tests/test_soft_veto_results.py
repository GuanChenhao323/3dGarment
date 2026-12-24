import csv
from pathlib import Path


def rows(name):
    with (Path("reports") / f"soft_veto_{name}.csv").open(encoding="ascii") as f:
        return list(csv.DictReader(f))


def test_arms():
    scores = {(r["group"], r["arm"]): r for r in rows("scores")}
    assert len(scores) == 16
    for row in rows("selection"):
        k = row["arm"]
        v = scores["all", k]
        assert (
            sum(int(x) for name, x in v.items() if name.startswith("removed_"))
            == int(row["removed"])
            == (0 if k == "keep" else 247)
        )
        assert (
            int(v["signed_joint"])
            <= int(v["signed_verified"])
            <= int(v["verified"])
            <= int(v["complete"])
        )
        assert [
            int(scores[g, k]["n"]) for g in ("all", "unseen", "novel", "changed")
        ] == [500, 111, 42, 151]
    for row in rows("pairs"):
        x = scores[row["group"], row["arm"]]
        y = scores[row["group"], row["vs"]]
        assert int(row["win"]) + int(row["tie"]) + int(row["loss"]) == int(x["n"])
        key = row["metric"]
        assert int(x[key]) - int(y[key]) == int(row["win"]) - int(row["loss"])
        if (
            row["metric"] == "signed_joint"
            and row["group"] == "all"
            and row["vs"] == "keep"
        ):
            t = [r for r in rows("transitions") if r["arm"] == row["arm"]]
            assert sum(int(r["lost"]) for r in t) == int(row["loss"])
            assert sum(int(r["gained"]) for r in t) == int(row["win"])


def test_cluster_values():
    scores = {r["arm"]: r for r in rows("scores") if r["group"] == "all"}
    table = rows("clusters")
    assert len(table) == 60
    for z in table:
        assert int(z["groups"]) == {"runs": 267, "exact": 325}[z["key"]]
        key = {"f1": "f1_ppm", "iou": "iou_ppm", "cut_avoided": "t1_fail"}.get(
            z["metric"], z["metric"]
        )
        diff = int(scores["soft"][key]) - int(scores[z["vs"]][key])
        scale = 1000000 if key.endswith("_ppm") else -1 if key == "t1_fail" else 1
        assert abs(float(z["mean"]) - diff / (scale * 500)) < 1e-8
    for z in rows("bounds"):
        v = scores[z["arm"]]
        assert int(z["low"]) == int(v["rescued_low"]) - int(v["new_high"])
        assert int(z["high"]) == int(v["rescued_high"]) - int(v["new_low"])


def test_soft_claims():
    text = Path("paper/manuscript.md").read_text(encoding="utf8")
    gains = next(r for r in rows("gains") if r["arm"] == "soft")
    assert gains["n"] == gains["rule_error"] == gains["prior_complete"] == "3"
    assert gains["self_error"] == "0" and gains["shared_all"] == "2"
    diff = next(r for r in rows("bounds") if r["arm"] == "soft")
    assert f"{diff['low']} to {diff['high']} net exclusions" in text
    assert rows("gate") == [{"n": "500", "advance": "0"}]
    v = next(
        r
        for r in rows("clusters")
        if r["key"] == "runs" and r["vs"] == "keep" and r["metric"] == "signed_verified"
    )
    assert v["positive"] == "1" and v["negative"] == "0"
    assert "Signed Joint remained at 87" in text
