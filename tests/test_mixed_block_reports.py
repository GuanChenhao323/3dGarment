"""Verify fixed budgets and autonomous choices against both earlier studies."""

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
                    "metric",
                    "arm",
                    "control",
                    "bank",
                    "family",
                    "mode",
                    "policy",
                )
                else int(v)
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def test_mixed_totals():
    scores = {
        (r["group"], r["arm"], r["budget"], r["policy"]): r
        for r in read("mixed_scores")
    }
    controls = {(r["group"], r["arm"], r["budget"]): r for r in read("block_scores")}
    upper = {(r["group"], r["metric"]): r for r in read("exhaustive_hits")}
    assert len(scores) == 108
    for (g, a, b, p), r in scores.items():
        assert (
            0
            <= r["exact"]
            <= r["sewn"]
            <= r["graph"]
            <= r["n"]
            == {"all": 500, "unseen": 111, "novel": 42}[g]
        )
        for k in ("graph", "sewn", "exact"):
            assert r[k] <= scores[g, a, b, "list"][k] <= scores[g, a, 64, "list"][k]
            if a in ("serial", "two") and p == "list":
                assert r[k] == controls[g, a, b][k]
            if (g, k) in upper:
                v = upper[g, k]
                assert r[k] <= v["n"] - v["neither"]
    support = read("mixed_support")
    assert len(support) == 30
    for r in support:
        g, a, b = r["group"], r["arm"], r["budget"]
        assert 0 <= r["width"] <= b * r["n"]
        assert r["n"] <= r["profiles"] <= r["n"] + r["width"]
        assert (
            0
            <= r["sewn_support"]
            <= r["degree_support"]
            <= r["new"]
            == scores[g, a, b, "list"]["sewn"] - scores[g, "first", b, "list"]["sewn"]
        )
    (trials,) = read("mixed_trials")
    assert 0 < trials["examined"] <= trials["trials"] <= 500 * 4096
    pairs = read("mixed_pairs")
    assert len(pairs) == 270
    for r in pairs:
        g, b, k, p = r["group"], r["budget"], r["metric"], r["policy"]
        assert (
            r["gain"] - r["loss"]
            == scores[g, "profile", b, p][k] - scores[g, r["control"], b, p][k]
        )
        assert r["lo"] <= r["hi"] and 1 < r["plans"] <= scores[g, "profile", b, p]["n"]


def test_mixed_plot():
    import xml.etree.ElementTree as xml

    from experiments.structure import plot_mixed_blocks as chart

    svg = chart.TARGET.read_text(encoding="utf-8")
    assert chart.plot() == svg
    assert len(xml.fromstring(svg).findall(".//{*}circle")) == 22


def test_mixed_decision():
    t = {
        (r["group"], r["arm"], r["policy"]): r
        for r in read("mixed_scores")
        if r["budget"] == 64
    }
    n = t["novel", "profile", "list"]["sewn"]
    flags = {
        "coverage": int(n >= 11),
        "allocation": int(
            n > max(t["novel", a, "list"]["sewn"] for a in ("mix", "total"))
        ),
        "preserve": int(t["unseen", "profile", "list"]["exact"] >= 13),
        "gain": int(
            t["all", "profile", "degree"]["sewn"]
            >= 5
            + max(
                t["all", a, "degree"]["sewn"]
                for a in ("serial", "two", "first", "mix", "total")
            )
        ),
        "novel": int(t["novel", "profile", "degree"]["sewn"] > 4),
        "exact": int(t["unseen", "profile", "degree"]["exact"] >= 6),
    }
    flags["rank_lists"] = flags["coverage"] * flags["allocation"] * flags["preserve"]
    flags["draw"] = flags["gain"] * flags["novel"] * flags["exact"]
    assert read("mixed_gate") == [flags]
