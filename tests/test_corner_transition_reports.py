"""Verify paired outcome partitions from the retrospective stage audit."""

import csv

from tests.test_corner_reports import data
from tests.test_cross_attach_reports import ROOT


def test_transition_margins():
    scores = {
        (v["arm"], v["stage"]): v for v in data("corner_scores") if v["group"] == "all"
    }
    with (ROOT / "corner_transitions.csv").open(encoding="ascii") as f:
        rows = list(csv.DictReader(f))
    assert (
        len(rows)
        == len({(r["control"], r["metric"], r["original"], r["coupled"]) for r in rows})
        == 85
    )
    for arm in ("free_image", "coupled_mode", "coupled_equal", "late_image"):
        for k, a in (("original", arm), ("coupled", "coupled_image")):
            z = scores[a, "final"]
            b = scores[a, "raw"]

            def count(m, label, arm=arm, k=k):
                return sum(
                    int(r["n"])
                    for r in rows
                    if r["control"] == arm and r["metric"] == m and r[k] == label
                )

            assert count("cut", "cleared") + count("cut", "remains") == b["t1_fail"]
            assert count("cut", "remains") == z["t1_fail"]
            assert count("cut", "clean") == 500 - b["t1_fail"]
            assert count("program", "joint") == z["joint"]
            assert count("program", "execution") == z["full_rule"] - z["joint"]
            assert count("program", "instruction") == z["complete"] - z["full_rule"]
            assert count("program", "unmatched") == 500 - z["complete"]
            assert count("t2", "complete") == z["strict"]
            assert count("t2", "partial") == z["t2"] - z["strict"]
            assert count("t2", "failed") == 500 - z["t2"]
