"""Reconcile raw counts, attribution and the fixed 8B and planner denominators."""

import csv
from pathlib import Path


def table(k):
    with (Path(__file__).resolve().parents[1] / "reports" / (k + ".csv")).open(
        encoding="utf8"
    ) as f:
        return list(csv.DictReader(f))


def test_external_header_replay():
    ref = {(r["support"], r["method"]): r for r in table("external_8b_header_scores")}
    for r in table("header_sources"):
        if r["subset"] != "all" or r["group"] in ("dev", "unseen", "novel", "missing"):
            continue
        x = ref["all" if r["group"] == "external" else r["group"], r["arm"]]
        for a, b in (
            ("n", "n"),
            ("parsed", "scored"),
            ("panels", "correct_panels"),
            ("both", "correct_both"),
            ("parsed_both", "scored_correct"),
        ):
            assert int(r[a]) == int(x[b])


def test_intersection_and_partition():
    stages = table("header_passes")
    assert len(stages) == 12
    for v in stages:
        assert sum(int(v[k]) for k in ("under", "same", "over")) == int(v["t2"])
        assert int(v["strict_both"]) <= int(v["both"]) <= int(v["same"])
        assert int(v["strict_both"]) <= int(v["strict"]) <= int(v["same"])
        if v["group"] == "dev":
            assert (int(v["t2"]), int(v["strict"])) == {
                "geometry_raw": (80, 64),
                "geometry_procedure": (109, 81),
                "program_emitted": (108, 78),
            }[v["method"]]
    for p in table("header_pairs"):

        def count(k, group=p["group"], field=p["screen"]):
            (v,) = [r for r in stages if r["group"] == group and r["method"] == k]
            return (
                int(v["t2"]) - int(v["under"])
                if field == "no_shortfall"
                else int(v["strict" if field == "complete" else field])
            )

        assert (
            count("program_emitted") - count(p["control"])
            == int(p["net"])
            == int(p["gain"]) - int(p["loss"])
        )


def test_coverage_of_missing_counts():
    totals = {x["group"]: x for x in table("header_support")}
    assert [
        int(totals[k]["n"]) for k in ("dev", "unseen", "novel", "missing", "external")
    ] == [500, 111, 42, 26, 112]
    for r in table("header_plans"):
        old = int(r["seven"])
        assert old + int(r["add_parsed"]) == int(r["union"])
        assert (
            int(r["add_parsed"]) <= int(r["add_raw"]) <= int(totals[r["group"]]["both"])
        )
        assert int(r["graph"]) <= old
        if r["group"] == "missing":
            assert old == 0
            assert int(r["add_parsed"]) == int(totals["missing"]["parsed_both"])
        if r["group"] == "novel":
            assert int(r["graph"]) == 14
