"""Reconcile S102 and S103 with the oriented-map bounds on the same development images."""

from pathlib import Path

from paper.plot_paired8_exclusive import figure
from tests.test_degree_forest_tables import records


def test_partition_and_legacy_counts():
    assert (Path(__file__).parents[1] / "paper" / "paired8_exclusive.svg").read_text(
        encoding="utf8"
    ) == figure()
    scores = {
        (r["arm"], r["subset"], r["method"]): r for r in records("paired8_free_scores")
    }
    changes = {
        (r["arm"], r["method"]): r
        for r in records("paired8_free_changes")
        if r["subset"] == "all" and r["metric"] == "match"
    }
    legacy = {
        (r["method"], r["metric"]): r
        for r in records("sewn_verification")
        if r["subset"] == "all"
    }
    bounds = {(r["arm"], r["subset"]): r for r in records("paired8_signed_residual")}
    for k in ("geometry_procedure", "program_emitted"):
        for r in records("free_competition"):
            if r["subset"] != "all" or r["drawing"] != k.split("_")[0]:
                continue
            m = r["variant"]
            assert scores[k, "all", m]["match"] == r["complete"] == r["signed"]
            for z in ("gain", "loss"):
                assert changes[k, m][z] == r["complete_" + z]
        missing = scores[k, "missing", "sewn"]
        z = bounds[k, "missing"]
        assert (
            missing["joint_proxy"] == z["panel_together"] == legacy[k, "joint"]["gain"]
        )
        assert missing["clean"] == z["panel_residual"] == legacy[k, "verified"]["gain"]
        assert z["n"] == 4 * z["together"]
        for a, b in [("match", "complete"), ("command", "full_rule")]:
            v = legacy[k, b]
            assert scores[k, "all", "original"][a] == v["right"]
            assert scores[k, "all", "sewn"][a] == v["left"]
