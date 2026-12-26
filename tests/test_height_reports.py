"""Validate spatial controls against the historical regional study."""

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
                    "method",
                    "support",
                )
                else int(v)
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def test_scores():
    scores = read("height_scores")
    assert len(scores) == 15
    past = {r["support"]: r for r in read("regional_scores") if r["method"] == "typed"}
    for r in scores:
        g = r["group"]
        assert r["n"] == past[g]["n"] == r["valid"] + r["failed"]
        assert r["n"] == r["missing"] + r["wrong"] + r["named"]
        assert 0 <= r["named"] <= r["complete"] <= r["valid"]
        assert r["mode_named"] <= r["complete"]
        assert r["hits"] <= r["match"] <= min(r["pred"], r["target"])
        assert r["target"] == past[g]["target"]
        assert (
            0
            <= r["exact"]
            <= r["oriented"]
            <= r["incidence"]
            <= r["both"]
            <= min(r["stitches"], r["panels"])
        )
        if r["arm"] == "regional":
            for k in r.keys() & past[g].keys():
                assert r[k] == past[g][k]


def test_matched_decisions():
    scores = {(r["group"], r["arm"]): r for r in read("height_scores")}
    pairs = read("height_pairs")
    assert len(pairs) == 60
    for r in pairs:
        g, m, k = r["group"], r["metric"], r["control"]
        a, b = scores[g, "height"], scores[g, k]
        d = r["gain"] - r["loss"]
        assert d == a[m] - b[m] and r["delta"] == round(d * 1e6 / a["n"])
        assert 1 < r["groups"] <= a["n"] and r["lo"] <= r["hi"]
    flags = {
        "orders": int(
            all(
                scores["all", "height"]["oriented"] - scores["all", k]["oriented"] >= 5
                for k in ("reverse", "mean", "shift")
            )
        ),
        "novel": int(
            all(
                scores["novel", "height"]["oriented"] > scores["novel", k]["oriented"]
                for k in ("mean", "reverse")
            )
        ),
        "programs": int(
            all(
                scores["all", "height"]["named"] >= scores["all", k]["named"]
                for k in ("regional", "mean")
            )
        ),
    }
    assert read("height_gate") == [{**flags, "draw": int(all(flags.values()))}]


def test_height_forest_plot():
    import xml.etree.ElementTree as xml

    from experiments.structure import plot_height_routing as chart

    svg = chart.TARGET.read_text(encoding="utf-8")
    assert chart.plot() == svg
    assert len(xml.fromstring(svg).findall(".//{*}circle")) == 6
