"""Validate endpoint counts against archived controls and the registered thresholds."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "reports"


def records(name):
    with (ROOT / (name + ".csv")).open(encoding="utf8") as fp:
        return list(csv.DictReader(fp))


def test_endpoints():
    result = {r["method"]: r for r in records("terminal_zones")}
    assert set(result) == {"original", "rigid", "restore"}
    base = result["original"]
    assert int(base["affected_frames"]) == 167
    assert int(base["final_pairs"]) == 409
    assert int(base["clear_steps"]) + int(base["proposed_hits"]) == 2400
    assert (
        int(base["modified"])
        == int(base["fallback"])
        == int(base["vertex_updates"])
        == 0
    )
    for m in ("rigid", "restore"):
        row = result[m]
        assert int(row["modified"]) == int(row["proposed_hits"]) > 0
        assert int(row["vertex_updates"]) >= int(row["modified"])
        assert int(row["clear_steps"]) == 2400
        assert int(row["affected_frames"]) == int(row["final_pairs"]) == 0
        assert int(row["eligible"]) == (
            int(row["qualified"]) >= 4 and int(row["fallback"]) == 0
        )


def test_individual_limit_checks():
    rows = records("terminal_changes")
    assert len(rows) == 12
    for r in records("terminal_zones"):
        m = r["method"]
        vals = {v["metric"]: v for v in rows if v["method"] == m}
        assert set(vals) == {"gap", "peak", "depth", "strain"}
        assert int(vals["peak"]["over"]) == -1
        for key, k in (
            ("gap", "gap_ok"),
            ("strain", "strain_ok"),
            ("depth", "body_ok"),
        ):
            v = vals[key]
            assert int(v["over"]) + int(r[k]) == 6
            assert (
                int(v["min_change"]) <= int(v["median_change"]) <= int(v["max_change"])
            )
            assert int(r["qualified"]) <= int(r[k]) <= 6
        assert int(r["qualified"]) <= int(r["local"]) <= 6
