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


def test_replay_coverage_and_common_denominators():
    coverage = table("native_flip_coverage", "support")
    audit = table("native_flip_audit", "support", "stage")
    for (tag,), n in coverage.items():
        assert n["n"] == sum(v for k, v in n.items() if k != "n")
        a = audit[tag, "matched"]
        assert a["n"] == n["close"] + n["moved"]
        for k, val in a.items():
            assert val == audit[tag, "close"][k] + audit[tag, "moved"][k]
        assert a["seams"] == a["common"] >= a["diff"] >= a["affected"]
        assert a["with_omitted"] <= a["omitted"]
        assert a["old_wrong"] <= a["old_bad"] <= a["vote_seams"]
        assert a["native_wrong"] <= a["native_bad"] <= a["vote_seams"]
        for stage in ("cached", "matched", "close", "moved"):
            z = audit[tag, stage]
            assert z["placement"] + z["other"] + z["default"] == z["seams"]
            assert z["placement_diff"] <= z["replaced"] <= z["seams"]
            assert (
                max(z["affected"], z["archive_conflict"], z["all_native_conflict"])
                <= z["n"]
            )
    assert coverage["all",]["n"] == 500 and coverage["dispute",]["n"] == 3
    assert (
        audit["complete", "matched"]["vote_seams"]
        == audit["all", "matched"]["vote_seams"]
    )


def test_replay_inventory_changes():
    rows = table("replay_sewn_inventory", "support", "reference", "level")
    old = table("contour_funnel", "support")
    a = table("native_flip_audit", "support", "stage")
    assert len(rows) == 109
    for (tag, ref, level), r in rows.items():
        assert r["after"] == r["before"] - r["lost"] + r["gained"]
        assert r["lost"] <= r["before"] <= r["n"] - r["gained"]
        assert r["affected"] <= min(r["n"], r["added"])
        if ref == "full":
            assert r["before"] == rows[tag, "common", level]["after"]
            assert r["lost"] + r["gained"] <= r["affected"]
        if ref == "common" and level in ("both", "incidence", "sewn_order"):
            assert r["lost"] == r["gained"] == 0
        if (tag,) in old and level in ("incidence", "exact") and ref == "common":
            assert r["before"] == old[tag,][level]
        if tag == "all":
            assert r["added"] == a["all", "matched"]["omitted"]
            for k, v in r.items():
                assert v == rows["close", ref, level][k] + rows["moved", ref, level][k]
    v = rows["together", "combined", "vote_map"]
    z = a["together", "matched"]
    assert v["added"] == 0
    assert v["before"] == v["n"] - z["old_wrong"]
    assert v["after"] == v["n"] - z["native_wrong"]
