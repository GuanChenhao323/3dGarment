"""Check all design and seam totals against the earlier named-address audit."""

import csv
from pathlib import Path


def read(name):
    with (Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")).open(
        encoding="ascii"
    ) as f:
        return [
            {
                k: v
                if k in ("group", "control", "change", "obstacle", "arm")
                else int(v)
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def test_populations():
    totals = read("height_map_opportunities")
    obstacles = read("height_map_obstacles")
    prior = {r["group"]: r for r in read("height_scores") if r["arm"] == "height"}
    assert len(totals) == 3 and len(obstacles) == 15
    assert {r["group"] for r in totals} == set(prior)
    for r in totals:
        g = r["group"]
        b = prior[g]
        block = {v["obstacle"]: v for v in obstacles if v["group"] == g}
        assert set(block) == {
            "count",
            "graph",
            "missing",
            "unmatched_names",
            "complete_names",
        }
        for k in (
            "n",
            "matched",
            "hits",
            "mode_hits",
            "height",
            "mode",
            "height_only",
            "extra_length",
        ):
            assert sum(v[k] for v in block.values()) == r[k]
        assert (
            r["matched"] == b["match"]
            and r["hits"] == b["hits"]
            and r["mode_hits"] == b["mode_hits"]
        )
        assert r["named_complete"] == b["complete"] == block["complete_names"]["n"]
        assert r["n"] == b["n"]
        changes = [
            v
            for v in read("height_named_changes")
            if v["group"] == g and v["control"] == "lookup"
        ]
        assert r["named_gain"] == sum(x["gain"] for x in changes)
        assert r["named_loss"] == sum(x["loss"] for x in changes)
        assert r["height_only"] == r["named_gain"] + r["extra"]
        assert r["mode_only"] >= r["named_loss"]
        for k in ("count", "graph", "missing"):
            assert block[k]["height"] == block[k]["mode"] == 0


def test_relaxed_recovery():
    for r in read("height_map_opportunities"):
        for stage in ("", "_length"):
            for k in ("height", "mode"):
                assert (
                    max(r[k + stage + "_only"], r["both" + stage])
                    <= r[k + stage]
                    <= r[k + stage + "_only"] + r["both" + stage]
                )
        assert r["extra_length"] <= min(r["length_and_advantage"], r["extra"])
        assert r["length_and_advantage"] <= min(
            r["height_only"], r["height_length_only"]
        )
        assert r["both_length"] <= r["both"]
        for k in ("height", "mode"):
            assert r[k + "_length"] <= min(r[k], r[k + "_self"])
        for k in ("height_only", "extra", "extra_length", "named_gain"):
            assert 0 <= r[k + "_groups"] <= min(r[k], r["groups"])
    (main,) = [r for r in read("height_map_opportunities") if r["group"] == "all"]
    assert main["groups"] == 325
    g = main["extra_length_groups"]
    assert read("height_map_gate") == [{"groups": g, "check_geometry": int(g >= 4)}]
