"""Independent checks on internal directed errors through the drawing pipeline."""

import csv
from pathlib import Path


def data():
    with (Path(__file__).resolve().parents[1] / "reports/corner_stages.csv").open(
        encoding="ascii"
    ) as f:
        return {
            (r["arm"], r["kind"], r["stage"]): {
                k: int(v) for k, v in r.items() if k not in ("arm", "kind", "stage")
            }
            for r in csv.DictReader(f)
        }


def test_violations():
    rows = data()
    assert len(rows) == 160
    for (a, k, s), r in rows.items():
        if k == "all":
            assert r["designs"] == 500
            for name in ("seams", "bad", "repaired", "introduced"):
                assert r[name] == sum(
                    rows[a, j, s][name]
                    for j in ("seam_equal", "ease", "gather")
                    if (a, j, s) in rows
                )
        assert 0 <= r["bad"] <= r["seams"]
        assert r["satisfied"] + r["unavailable"] <= r["designs"]
        if s == "goals" and (a.startswith("coupled_") or a == "late_image"):
            assert not r["bad"]
        if s == "goals" and (a.startswith("free_") or a == "signal_image"):
            assert r["bad"] == rows[a, k, "before"]["bad"]
        if s != "before" and not r["unavailable"]:
            prev = {
                "goals": "before",
                "after": "goals",
                "raw": "after",
                "final": "raw",
            }[s]
            assert r["bad"] == rows[a, k, prev]["bad"] - r["repaired"] + r["introduced"]

    assert all(
        rows[a, "all", "final"]["satisfied"] == n
        for a, n in {
            "free_image": 143,
            "signal_image": 308,
            "late_image": 475,
            "coupled_image": 477,
            "coupled_mode": 479,
            "coupled_equal": 480,
            "mode_image": 267,
        }.items()
    )
