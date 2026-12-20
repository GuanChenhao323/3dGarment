"""Reconcile public aggregate evidence without access to the private drawings."""

import csv
from pathlib import Path

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def data(stem):
    with (REPORTS / (stem + ".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_first_changes_and_augmented_control():
    first = {
        (r["support"], r["method"]): r
        for r in data("slotdev_counts")
        if r["pick"] == "first"
    }
    for r in data("slotaug_counts"):
        y = first[r["support"], r["method"]]
        if r["context"] == "original":
            assert all(r[k] == y[k] for k in ("order", "type", "role", "full", "n"))
    for r in data("slotdev_pairs"):
        if r["pick"] == "first":
            k = r["metric"]
            assert int(r["gain"]) - int(r["loss"]) == int(
                first[r["support"], "ordinal"][k]
            ) - int(first[r["support"], "named"][k])


def test_correspondence_failures_explain_total():
    results = data("slotdraw_counts")
    for arm, gain, loss in (("geometry", 44, 26), ("program", 33, 20)):
        groups = [r for r in data("slotloss_maps") if r["arm"] == arm]
        levels = [r for r in data("slotloss_levels") if r["arm"] == arm]
        sizes = [r for r in levels if r["after"] == "sized"]
        assert sum(int(r["n"]) for r in groups) == 500
        assert [sum(int(r[k]) for r in sizes) for k in ("gain", "loss")] == [gain, loss]
        for k in ("changed", "unmatched", "role_gain", "role_loss", "gain", "loss"):
            assert sum(int(r[k]) for r in levels) == sum(int(r[k]) for r in groups)
        for m in ("named", "ordinal"):
            (row,) = [
                r
                for r in results
                if (r["support"], r["arm"], r["method"]) == ("all", arm, m)
            ]
            for k in ("harm", "correct", "t1_fail", "repair", "full_rule", "joint"):
                assert sum(int(r[m + "_" + k]) for r in groups) == int(row[k])
        (complete,) = [r for r in groups if r["stratum"] == "complete"]
        assert complete["ordinal_harm"] == complete["named_harm"]
