from itertools import combinations
from xml.etree import ElementTree

from plot_amount_hull import ROOT, figure

from tests.test_plan_evidence_tables import read


def test_hull_matches_singles_and_respects_inclusion():
    data = read("carc_hull")
    hull = {(r["sources"], r["choice"]): r for r in data}
    assert len(hull) == len(data) == 30
    orig = {
        r["method"]: r for r in read("paired8_amount_scores") if r["arm"] == "program"
    }
    support = {(r["source"], r["menu"]): r for r in read("carc_support")}
    assert len(support) == 16
    expected = {
        "E": orig["original"]["full_rule"],
        "M": orig["typed"]["full_rule"],
        "F": support["emitted", "frequency1"]["full"],
        "C": support["emitted", "contour1"]["full"],
    }
    keys = ("full", "subset", "pairs", "designs")
    for (mask, mode), row in hull.items():
        assert row["n"] == 500 and row["eligible"] == 96
        assert 0 <= row["designs"] <= row["subset"] <= 29
        assert row["subset"] <= row["full"] <= 96
        assert row["pairs"] <= 41 and row["designs"] <= 2 * row["pairs"]
        assert all(row[k] <= hull[mask, "hull"][k] for k in keys)
        if len(mask) == 1:
            assert row["full"] == expected[mask] and row["pairs"] == 0
        else:
            for sub in combinations(mask, len(mask) - 1):
                assert all(hull["".join(sub), mode][k] <= row[k] for k in keys)
    for source in ("procedure", "emitted"):
        for choice in ("frequency", "contour"):
            for key in (
                "full",
                "all_pairs",
                "all_designs",
                "roles_pairs",
                "roles_designs",
            ):
                values = [
                    support[source, k][key]
                    for k in [
                        choice + "1",
                        choice + "2",
                        choice + "4",
                        "support",
                        "role",
                    ]
                ]
                assert values == sorted(values)
    ranges = {(r["subset"], r["kind"]): r for r in read("carc_range")}
    for kind in ("gather", "ease"):
        for k in ("inside", "higher", "lower"):
            assert 0 <= ranges["in_pairs", kind][k] <= ranges["eligible", kind][k]


def test_figure():
    s = figure()
    assert (ROOT / "paper/amount_hull.svg").read_text(encoding="utf8") == s
    assert ElementTree.fromstring(s).get("viewBox") == "0 0 1100 554"
