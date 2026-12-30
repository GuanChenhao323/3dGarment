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


def test_direction_only():
    table = records("longer_donor_scores")
    assert len(table) == 12
    scores = {(r["support"], r["method"]): r for r in table}
    earlier = next(
        r for r in records("paired8_lookup_scores") if r["method"] == "program_emitted"
    )
    # This table counts flips for each type. The earlier one counted recovered rules.
    assert all(
        v == earlier[k]
        for k, v in scores["all", "emitted"].items()
        if k in earlier and k not in ("method", "ease", "gather")
    )
    for r in records("channel_checks"):
        a = scores[r["support"], "emitted"]
        assert (r["n"], r["original"], r["joint"]) == (
            a["n"],
            a["verified"],
            a["joint"],
        )
    for r in records("longer_donor_changes"):
        k = r["metric"]
        a, b = [scores[r["support"], x] for x in ("emitted", "longer")]
        assert r["increase"] + r["decrease"] + r["tie"] == r["n"] == a["n"] == b["n"]
        if k.endswith("_ppm"):
            assert abs(b[k] - a[k] - r["net"] / r["n"]) <= 1
        else:
            assert b[k] - a[k] == r["net"]
        if k in ("verified", "joint", "full_rule", "t2", "t1_fail"):
            assert r["increase"] - r["decrease"] == r["net"]
    for group in ("all", "five", "ease", "gather", "others", "changed"):
        a, b = [scores[group, x] for x in ("emitted", "longer")]
        for k in (
            "kind",
            "complete",
            "matched",
            "generation_rejected",
            "ease",
            "gather",
            "ties",
        ):
            assert a[k] == b[k]
        assert b["side"] - a["side"] == b["flip_hits"] - a["flip_hits"]
        assert a["flip_hits"] + b["flip_hits"] <= a["ease"] + a["gather"]
        assert not b["solver_failed"]
    for k in scores["all", "longer"]:
        if k in ("support", "method", "iou_ppm", "f1_ppm"):
            continue
        for x in ("emitted", "longer"):
            assert scores["all", x][k] == scores["five", x][k] + scores["others", x][k]
            assert scores["five", x][k] == scores["ease", x][k] + scores["gather", x][k]
        assert (
            scores["all", "emitted"][k] - scores["changed", "emitted"][k]
            == scores["all", "longer"][k] - scores["changed", "longer"][k]
        )


def test_geometric_pass_can_hide_side_error():
    scores = {(r["support"], r["method"]): r for r in records("longer_donor_scores")}
    for group, field, a, b in [
        ("all", "verified", 76, 76),
        ("all", "joint", 64, 63),
        ("all", "flip_hits", 94, 29),
        ("five", "flip_hits", 6, 0),
        ("five", "joint", 2, 1),
        ("five", "verified", 5, 5),
    ]:
        assert [scores[group, x][field] for x in ("emitted", "longer")] == [a, b]
    row = next(
        r
        for r in records("longer_donor_changes")
        if r["metric"] == "verified" and r["support"] == "all"
    )
    assert row["tie"] == 500
