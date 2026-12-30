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


def test_each_difference_reconciles():
    rows = records("development_reader_paths")
    data = {(r["metric"], r["path"], r["step"]): r for r in rows}
    assert len(data) == len(rows) == 142
    for r in rows:
        assert r["higher"] + r["lower"] + r["ties"] == r["n"] == 500
        assert r["lo_ppm"] <= r["ppm"] <= r["hi_ppm"]
        if r["metric"] not in ("iou", "f1") and r["path"] in (
            "first",
            "last",
            "total",
            "direct",
        ):
            assert r["ppm"] == 2000 * (r["higher"] - r["lower"])
    for m in ("t2", "strict", "verified", "joint", "iou", "f1"):
        target = data[
            m,
            "total",
            "geometry_equal" if m in ("verified", "joint") else "geometry_raw",
        ]
        for k in ("first", "last", "average", "interaction"):
            assert (
                abs(
                    sum(r["ppm"] for r in rows if r["metric"] == m and r["path"] == k)
                    - (0 if k == "interaction" else target["ppm"])
                )
                <= 3
            )
        for k in ("drawing", "length", "procedure", "emitted"):
            first, last, avg, change = [
                data[m, t, k]["ppm"]
                for t in ("first", "last", "average", "interaction")
            ]
            assert abs(first + last - 2 * avg) <= 2 and abs(first - last - change) <= 1


def test_frozen_contrasts_reproduced():
    old = {
        (r["control"], r["metric"].removesuffix("_ppm")): r
        for r in records("paired8_lookup_pairs")
        if r["method"] == "program_emitted"
    }
    reproduced = 0
    for r in records("development_reader_paths"):
        if r["path"] != "direct" or r["step"] == "program_length":
            continue
        a = old[r["step"], r["metric"]]
        assert (a["higher"], a["lower"], a["tied"]) == (
            r["higher"],
            r["lower"],
            r["ties"],
        )
        for k in ("ppm", "lo_ppm", "hi_ppm"):
            assert abs(a[k] - r[k]) <= 1
        reproduced += 1
    assert reproduced == 18


def test_procedure_vs_measurement():
    scores = {r["method"]: r for r in records("paired8_lookup_scores")}
    for r in records("development_reader_paths"):
        if (
            r["path"] == "direct"
            and r["step"] == "program_length"
            and r["metric"] not in ("iou", "f1")
        ):
            assert (
                r["higher"] - r["lower"]
                == scores["program_emitted"][r["metric"]]
                - scores["program_length"][r["metric"]]
            )
