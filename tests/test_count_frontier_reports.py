"""Check paired proposal coverage, candidate displacement and search decisions."""

import csv
from pathlib import Path


def read(name):
    with (Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")).open(
        encoding="ascii"
    ) as f:
        return [
            {
                k: v
                if k
                in (
                    "group",
                    "support",
                    "mode",
                    "bank",
                    "metric",
                    "against",
                    "before",
                    "after",
                )
                else int(v)
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def test_coverage():
    scores = {(r["group"], r["bank"]): r for r in read("count_frontier_scores")}
    assert len(scores) == 16
    for (g, k), r in scores.items():
        n = r["n"]
        assert n == {"all": 500, "unseen": 111, "novel": 42, "miss": 159}[g]
        assert n <= r["variety"] <= r["width"] <= 4 * n
        if k == "distinct":
            assert r["width"] == r["variety"]
        assert (
            0
            <= r["program"]
            <= r["sewn"]
            <= r["graph"]
            <= r["both"]
            <= r["stitches"]
            <= n
        )
        assert 0 <= r["exact"] <= r["sewn"] and 0 <= r["new_order"] <= r["sewn"]
        assert 0 <= r["new_total"] <= r["stitches"]
    for old in read("degcover_counts"):
        k = old["mode"]
        if k != "first":
            new = scores[old["support"], k]
            assert all(
                old[field] == new[field]
                for field in ("n", "width", "graph", "sewn", "exact", "program")
            )
    rows = read("count_frontier_pairs")
    assert (
        len(rows) == len({(r["group"], r["against"], r["metric"]) for r in rows}) == 72
    )
    for r in rows:
        g, k, m = r["group"], r["against"], r["metric"]
        delta = scores[g, "distinct"][m] - scores[g, k][m]
        assert r["gain"] - r["loss"] == delta
        assert r["diff_ppm"] == round(delta * 1e6 / r["n"])
        assert (
            0 <= r["gain_new_total"] <= r["gain"] and 0 <= r["lost_total"] <= r["loss"]
        )
    v = scores["all", "distinct"]
    better = all(
        v["sewn"] >= scores["all", k]["sewn"] + 5
        and scores["unseen", "distinct"]["sewn"] > scores["unseen", k]["sewn"]
        for k in ("original", "degree")
    )
    (gate,) = read("count_frontier_gate")
    assert gate["pass"] == int(
        better
        and v["program"] >= scores["all", "original"]["program"]
        and scores["miss", "distinct"]["new_order"] > 0
    )


def test_displacements():
    pairs = {
        (r["group"], r["against"]): r
        for r in read("count_frontier_pairs")
        if r["metric"] == "sewn"
    }
    scores = {(r["group"], r["bank"]): r for r in read("count_frontier_scores")}
    rows = read("displacement_counts")
    assert len(rows) == len({(r["group"], r["against"]) for r in rows}) == 8
    flow = read("displacement_flows")
    for r in rows:
        k = (r["group"], r["against"])
        cells = [c for c in flow if (c["group"], c["against"]) == k]
        assert sum(c["n"] for c in cells) == r["n"]
        for side, v in (("before", k), ("after", (k[0], "distinct"))):
            assert (
                sum(c["n"] for c in cells if c[side] == "signed") == scores[v]["sewn"]
            )
            assert (
                sum(c["n"] for c in cells if c[side] != "absent")
                == scores[v]["stitches"]
            )
        assert (
            sum(
                c["n"]
                for c in cells
                if c["before"] == "absent" and c["after"] != "absent"
            )
            == r["new_count"]
        )
        assert all(
            r[v] == pairs[k][v]
            for v in ("gain", "loss", "gain_new_total", "lost_total")
        )
        assert (
            sum(
                r[z]
                for z in (
                    "width",
                    "node_limit",
                    "solution_limit",
                    "exhausted",
                    "tie",
                    "strict",
                )
            )
            == r["loss"]
        )
        assert r["majority"] == int(2 * r["strict"] > r["loss"])
