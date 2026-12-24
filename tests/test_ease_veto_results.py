import csv
from pathlib import Path


def rows(name):
    with (Path("reports") / f"ease_veto_{name}.csv").open(encoding="ascii") as f:
        return [
            {k: int(x) if x.lstrip("-").isdigit() else x for k, x in row.items()}
            for row in csv.DictReader(f)
        ]


def test_same_counts_and_scores():
    scores = {(r["group"], r["arm"]): r for r in rows("scores")}
    assert len(scores) == 16
    for v in rows("selection"):
        z = scores["all", v["arm"]]
        assert v["removed"] == sum(x for k, x in z.items() if k.startswith("removed_"))
        assert 500 == z["valid"] == v["n"]
        assert z["signed_joint"] <= z["joint"] <= z["verified"] <= z["complete"]
    for r in rows("pairs"):
        a = scores[r["group"], r["arm"]]
        b = scores[r["group"], r["vs"]]
        assert a[r["metric"]] - b[r["metric"]] == r["win"] - r["loss"]
        assert a["n"] == r["win"] + r["loss"] + r["tie"]
    assert rows("gate") == [{"n": 500, "advance": 0}]


def test_disagreements():
    v = [r for r in rows("roles") if r["group"] == "all"]
    assert sum(r[k] for r in v for k in ("seam_equal", "ease", "gather")) == 2477
    assert (
        sum(r["gather"] for r in v if r["reference"] in ("seam_equal", "ease")) == 205
    )
