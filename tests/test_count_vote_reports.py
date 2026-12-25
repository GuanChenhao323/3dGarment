"""Check single-output effects against each frozen candidate bank."""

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
                    "arm",
                    "control",
                )
                else int(v)
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def test_coverage_and_pairs():
    lists = {(r["group"], r["bank"]): r for r in read("count_frontier_scores")}
    scores = {(r["group"], r["arm"]): r for r in read("count_vote_scores")}
    assert len(scores) == 16
    for (g, k), r in scores.items():
        assert (
            0
            <= r["program"]
            <= r["sewn"]
            <= r["graph"]
            <= r["both"]
            <= r["stitches"]
            <= r["n"]
        )
        assert 0 <= r["exact"] <= r["sewn"] <= r["within"] <= r["available"]
        assert 0 <= r["supported"] <= r["available"]
        if k != "first":
            assert r["available"] == lists[g, k]["sewn"]
            assert all(
                r[f] <= lists[g, k][f]
                for f in ("graph", "both", "stitches", "program", "exact")
            )
        else:
            assert r["changed"] == 0 and r["available"] == r["sewn"]
        if k == "distinct":
            assert r["sewn"] == r["within"]
    pairs = read("count_vote_pairs")
    assert (
        len(pairs)
        == len({(r["group"], r["control"], r["metric"]) for r in pairs})
        == 72
    )
    for r in pairs:
        g, k, m = r["group"], r["control"], r["metric"]
        a, b = scores[g, "distinct"], scores[g, k]
        assert a[m] - b[m] == r["gain"] - r["loss"]
        assert (
            r["delta_ppm"] == round(1e6 * (a[m] - b[m]) / a["n"]) and r["lo"] <= r["hi"]
        )


def test_decision_and_exclusive_cases():
    scores = {(r["group"], r["arm"]): r for r in read("count_vote_scores")}

    def better(g, m, n):
        return scores[g, "distinct"][m] >= n + max(
            scores[g, k][m] for k in ("first", "original", "degree")
        )

    (z,) = read("count_vote_gate")
    assert z["gain5"] == int(better("all", "sewn", 5))
    assert z["program"] == int(better("all", "program", 0))
    assert z["unseen"] == int(better("unseen", "sewn", 0))
    assert z["advance"] == z["gain5"] * z["program"] * z["unseen"]
    (old,) = [
        r
        for r in read("count_frontier_pairs")
        if (r["group"], r["metric"], r["against"]) == ("all", "sewn", "original")
    ]
    for side, field in (("new", "gain"), ("lost", "loss")):
        assert (
            0
            <= z[side + "_sewn"]
            <= z[side + "_supported"]
            <= z[side + "_available"]
            == old[field]
        )
