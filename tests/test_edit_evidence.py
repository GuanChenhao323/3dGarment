"""Check the paper against anonymous aggregates without loading a single drawing."""

from pathlib import Path

from paper import plot_edit_scope, plot_one_gather
from tests.test_degree_forest_tables import records

PAPER = Path(__file__).resolve().parents[1] / "paper"


def test_edit_graphics():
    for module in (plot_one_gather, plot_edit_scope):
        path = PAPER / (Path(module.__file__).stem.removeprefix("plot_") + ".svg")
        assert module.figure() == path.read_text(encoding="utf8")


def test_interventions_and_proposals_in_paper():
    main = (PAPER / "manuscript.md").read_text(encoding="utf8")
    scores = {
        row["method"]: row
        for row in records("one_gather_scores")
        if row["group"] == "all"
    }
    h = scores["height"]
    assert f"Of {h['designs']} inputs, {h['answered']} received an answer" in main
    assert h["named"] == scores["single"]["named"]
    assert f"left {h['named']} complete named programs" in main
    changes = {
        row["method"]: row
        for row in records("query_gather_response")
        if row["endpoint"] == "physical" and row["scope"] == "all"
    }
    a, b = changes["tied"], changes["all"]
    assert f"on {a['exact']} of those {a['active']} edits" in main
    assert f"proposed {b['extra']} extra changes" in main
    proposals = {
        row["method"]: row
        for row in records("edit_scope_scores")
        if row["endpoint"] == "physical"
        and row["group"] == "unseen"
        and row["budget"] == 3
    }
    x = proposals["soft"]
    assert x["edits"] == a["responding"] == b["responding"]
    assert x["hit"] == proposals["pairs"]["hit"]
    assert f"on {x['hit']} of {x['edits']} edits" in main
    assert f"For {x['edits'] - x['eligible']} edits" in main


def test_affected_joins_and_contour_costs():
    more = (PAPER / "additional_experiments.md").read_text(encoding="utf8")
    scores = {
        (r["group"], r["map"]): r
        for r in records("edit_map_scores")
        if r["endpoint"] == "physical"
    }
    for key in ("gg", "ng", "gn", "nn"):
        x, sub = scores["unseen", key], scores["novel", key]
        panel = "Geometry" if key[0] == "g" else "Predicted name"
        edge = "Geometry" if key[1] == "g" else "Index"
        assert (
            f"| {panel} | {edge} | {x['flip_hits']} | {x['oriented']} | {sub['oriented']} |"
            in more
        )
    (r,) = [
        row
        for row in records("edit_map_costs")
        if (row["endpoint"], row["group"], row["event"])
        == ("physical", "unseen", "panel_only_fix")
    ]
    scale = r["cost_pairs"] * 1000
    assert f"Among {r['cost_pairs']} of those {r['n']}" in more
    assert (
        f"from {r['geometric_um_sum'] / scale:.2f} to {r['named_um_sum'] / scale:.2f} mm"
        in more
    )
