import csv
from pathlib import Path


def records(name):
    with (
        Path(__file__)
        .resolve()
        .parents[1]
        .joinpath("reports", name + ".csv")
        .open(encoding="utf8") as f
    ):
        return [
            {k: int(v) if v.lstrip("-").isdigit() else v for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def test_frame_decomposition_reproduces_published_changes():
    t = {(r["group"], r["arm"], r["stage"]): r for r in records("joint_timing_scores")}
    rows = records("projection_chamfer_change")
    assert len(rows) == 4
    for r in rows:
        g, k = r["group"], r["arm"]
        assert r["before"] == t[g, k, "raw"]["cd_um_sum"]
        assert r["after"] == t[g, k, "final"]["cd_um_sum"]
        assert r["change"] == r["after"] - r["before"]
        assert r["tail_change"] == r["frame_um"] + r["centering_um"] + r["rematch_um"]
        assert r["rematch_um"] <= 0
        assert max(r["vertex_um"], r["sample_um"]) <= 10000
        assert r["tail"] == r["cut"]
    a = next(r for r in rows if (r["group"], r["arm"]) == ("all", "aa"))
    assert a["tail"] == 3 and a["center_um"] > 22000000
    assert (a["change"] - a["tail_change"]) == 4966
