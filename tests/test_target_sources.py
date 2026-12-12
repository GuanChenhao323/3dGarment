import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from attribute_generated_reach import source_map
from summarize_program_targets import report
from trace_target_mismatch import provenance, restore


def test_direction_from_stitch_order_and_declared_sides():
    a, b = ("a", 0), ("b", 1)
    x, y = ["x", 4], ["y", 2]
    p = SimpleNamespace(stitches=[SimpleNamespace(a=a, b=b)])
    c = SimpleNamespace(
        meta={"stitch": 0, "source": "gt_match", "gt_edges": [x, y]},
        args={"a": b, "b": a},
    )
    assert source_map(p, SimpleNamespace(constraints=[c])) == {(a, b): [y, x]}
    d = {"type": "gather", "args": {"a": y, "b": x, "r": 1.2344}}
    assert restore(["gather", y, x, 1.234], d) == ["gather", y, x, 1.2344]
    with pytest.raises(ValueError):
        restore(["gather", x, y, 1.234], d)
    with pytest.raises(ValueError):
        restore(["gather", y, x, 1.235], d)


def test_source_flags_and_reproduction():
    assert (
        provenance({"intent_uncertain": True, "uncertain_cause": "stored_run_drift"})
        == "uncertain_drift"
    )
    assert provenance({"program_mismatch_unexplained": True}) == "unexplained"
    assert provenance({"program_warning": True}) == "other"
    r = report(Path(__file__).resolve().parents[1] / "reports")
    assert r["seams"]["blocked"] == {"all": 104, "flagged": 104, "remaining": 0}
    assert r["designs"]["solved_both"] == 446


def test_archived_source_counts_reconcile_with_original_seam_replay():
    from summarize_reach_sources import summarize

    stats = summarize(Path(__file__).resolve().parents[1] / "reports")
    assert stats["within_impossible"] == 394
    assert stats["all_within_eligible"] == 91
    assert stats["all_within_fail"] - stats["all_within_blocked"] == 2
