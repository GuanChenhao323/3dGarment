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


def test_population_and_source_scores():
    s = {(r["group"], r["arm"]): r for r in records("joint_cut_totals")}
    assert len(s) == 15
    old = {
        (r["group"], r["arm"], r["stage"]): r for r in records("joint_timing_scores")
    }
    for (g, k), r in s.items():
        assert r["n"] == {"all": 500, "unseen": 111, "novel": 42}[g]
        if k in ("aa", "ma", "free"):
            for m in r:
                j = m + "_sum" if m in ("iou_ppm", "f1_ppm", "cd_um") else m
                assert r[m] == old[g, k, "final"][j]


def test_cut_partition_and_replay():
    s = {(r["group"], r["arm"]): r for r in records("joint_cut_totals")}
    old = {
        (r["group"], r["arm"]): r
        for r in records("joint_timing_scores")
        if r["stage"] == "raw"
    }
    for r in records("joint_cut_origins"):
        g, k = r["group"], r["arm"]
        assert r["persistent"] + r["removed"] == r["fallbacks"] == old[g, k]["t1_fail"]
        assert r["persistent"] + r["introduced"] == s[g, k]["t1_fail"]
        assert r["introduced"] + r["clean"] + r["fallbacks"] == r["n"]
        assert (
            max(s[g, j]["joint"] for j in ("ga", "gm", "aa", "ma", "free"))
            <= r["union"]
            <= r["n"]
        )
    pairs = records("joint_cut_pairs")
    assert len(pairs) == 90
    for r in pairs:
        a, b = (s[r["group"], r[k]] for k in ("arm", "control"))
        m = r["metric"]
        d = a[m] - b[m]
        scale = 1 if m.endswith("_ppm") else 1000000
        if scale > 1:
            assert d == r["higher"] - r["lower"]
        assert abs(r["delta"] - d * scale / a["n"]) <= 0.500001
