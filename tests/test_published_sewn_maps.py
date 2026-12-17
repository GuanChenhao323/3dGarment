"""Reconcile structural and rest-mesh diagnostics without any private garments."""

import csv
from pathlib import Path


def table(name, *labels):
    with (Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")).open(
        encoding="ascii"
    ) as f:
        rows = list(csv.DictReader(f))
    data = {
        tuple(r[k] for k in labels): {
            k: int(v) for k, v in r.items() if k not in labels
        }
        for r in rows
    }
    assert len(data) == len(rows)
    return data


def test_orientation_partition():
    a = table("sewn_map_audit", "support", "menu", "metric")
    s = table("contour_menu", "support", "menu")
    assert len(a) == 48
    for (tag, arm, k), t in a.items():
        assert (
            t["eligible"]
            == s[tag, arm][k]
            == sum(
                t[q] for q in ("order", "flip", "opening", "subdivision", "preserved")
            )
        )
        assert t["flip"] <= t["any_flip"] <= t["flip_bad"] <= t["seams"]
        if k == "together":
            assert t["preserved"] <= s[tag, arm]["exact_together"]


def test_flip_harms_mesh_and_controls():
    a = table("sewn_map_audit", "support", "menu", "metric")
    c = table("seam_parity", "support")
    f = table("seam_flip_controls", "support", "method")
    for (tag, _), r in f.items():
        count = a["all", "vote", tag]
        assert r["n"] == c[tag,]["n"] == count["eligible"]
        assert r["seams"] == count["seams"]
        assert r["original_bad"] == count["flip_bad"]
        assert r["flagged"] + r["false"] == c[tag,]["conflict"]
        assert r["wrong"] == count["any_flip"] >= r["flagged"]
        assert r["bad"] == r["original_bad"] + r["introduced"] - r["corrected"]
    m = table("seam_mesh_change")[()]
    assert m["n"] == m["valid"] == a["all", "vote", "together"]["any_flip"]
    assert m["seams"] == a["all", "vote", "together"]["flip_bad"]
    assert m["ends"] == 2 * m["seams"] <= m["changed"] <= m["nodes"] <= m["all_nodes"]
    assert m["nodes"] - m["changed"] <= m["seams"]
