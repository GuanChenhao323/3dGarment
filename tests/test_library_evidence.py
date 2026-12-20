"""The public tables must distinguish necessary conditions from solver results."""

import csv
from pathlib import Path


def rows(k):
    with (
        Path(__file__).resolve().parents[1] / "reports" / ("panel" + k + ".csv")
    ).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_motion_accounting():
    x = {(r["support"], r["arm"], r["bank"]): r for r in rows("move_counts")}
    assert len(x) == 8
    for s in rows("gap_partition"):
        key = (s["support"], s["arm"])
        for mode in ("start", "extended"):
            r = x[key[0], key[1], mode]
            both, own, ref, neither = [
                int(s[mode + "_" + k])
                for k in ("both", "own_only", "ref_only", "neither")
            ]
            assert both + own + ref + neither == 42
            assert (
                both + own
                == int(r["solved"])
                <= int(r["possible"])
                <= int(r["local"])
                <= 42
            )
            assert both + ref == int(r["independent"])
            assert (
                int(r["before"]) - int(r["after"]) == int(r["repair"])
                and int(r["harm"]) == 0
            )
            assert int(r["max_motion_um"]) <= 10000
        assert (
            sum(
                int(s[t])
                for t in ("all_blocked", "chosen_blocked", "remaining", "attained")
            )
            == 42
        )
        assert (
            int(s["all_blocked"]) + int(x[key[0], key[1], "extended"]["possible"]) == 42
        )
        if key == ("novel", "predicted"):
            assert int(s["start_own_only"]) == 33 and int(s["start_both"]) == 1


def test_nested_feasibility():
    for r in rows("compat_counts"):
        assert int(r["joint"]) <= int(r["block"]) <= int(r["local"]) <= 42
        assert (
            sum(int(r[t]) for t in ("fail_local", "fail_block", "fail_joint", "joint"))
            == 42
        )
        if r["bank"] == "extended":
            assert int(r["start"]) <= int(r["joint"])
