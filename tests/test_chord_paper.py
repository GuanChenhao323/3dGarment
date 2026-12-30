"""Ensure the supplement quotes all projected drawings and the correct training contexts."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MORE = (ROOT / "paper/additional_experiments.md").read_text(encoding="utf8")


def test_projected_arm_counts():
    with (ROOT / "reports/exposed_scores.csv").open(encoding="utf8") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["group"] == "all" and r["stage"] == "final"
        ]
    assert len(rows) == 3
    for r in rows:
        vals = [r[k] for k in ("complete", "verified", "joint", "t1_fail")]
        vals.extend(
            f"{int(r[k]) / int(r['n']) / 1e6:.5f}"[1:] for k in ("iou_ppm", "f1_ppm")
        )
        assert "| " + r["arm"].title() + " |" + "|".join(vals) + "|" in MORE


def test_same_error_when_reconstructed():
    with (ROOT / "reports/origin_chords.csv").open(encoding="utf8") as f:
        s = {r["arm"]: int(r["mean_um"]) / 1000 for r in csv.DictReader(f)}
    assert s["both"] == s["teacher"]
    assert f"from {s['original']:.3f} to {s['origin']:.3f} mm" in MORE
    assert f"from {s['counts']:.3f} to {s['both']:.3f} mm" in MORE
    assert "cyclic_origin.svg" in MORE
