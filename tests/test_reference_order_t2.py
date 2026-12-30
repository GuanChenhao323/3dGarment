"""A list-order change alone can turn a satisfied gather into a failed fallback."""

from dataclasses import replace

import numpy as np

from sewable.check import check_pattern
from sewable.core import Panel, Pattern, Stitch, seam_relations_from_stitches
from sewable.core.geometry import Line
from sewable.eval.sewability import intent_transfer, t2_from_report


def reorder(p):
    return replace(p, panels=dict(reversed(list(p.panels.items()))))


def score(p, target, truth):
    rules, info = intent_transfer(p, target, truth)
    report = check_pattern(p, rules).to_json()
    assert report["summary"]["T0"]["status"] != "fail"
    assert info["n_declared"] == 0
    return (
        info["n_gt_match"],
        [c.type for c in rules.constraints],
        t2_from_report(report),
    )


def rectangle(name, w, h):
    points = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=float)
    ends = [(i, (i + 1) % 4) for i in range(4)]
    return Panel(name, points, ends, [Line(points[i], points[j]) for i, j in ends])


def example(delta=0):
    panels = [
        rectangle("left", 180, 80),
        rectangle("right", 180, 80 + delta),
        rectangle("wide", 225, 120),
        rectangle("narrow", 180, 120),
    ]
    seams = [
        Stitch(
            ("wide", 0),
            ("left", 0),
            type="gather",
            intent_source="program",
            meta={"ratio": 1.25},
        ),
        Stitch(("narrow", 0), ("right", 0), type="plain", intent_source="program"),
        Stitch(("wide", 1), ("narrow", 3), type="plain", intent_source="program"),
    ]
    p = Pattern("two cuffs", {s.name: s for s in panels}, seams)
    constraints = seam_relations_from_stitches(p, provenance="harvested")
    return p, constraints


def test_reference_order_failure_with_a_retained_stitch():
    p, truth = example()
    target = reorder(p)
    assert list(target.panels) == list(p.panels)[::-1]
    assert target.stitches is p.stitches
    assert all(target.panels[k] is v for k, v in p.panels.items())
    a = score(p, p, truth)
    b = score(p, target, truth)
    assert a == (3, ["gather", "seam_equal", "seam_equal"], True)
    assert b == (1, ["seam_equal"] * 3, False)


def test_reference_order_with_distinct_cuff_heights():
    p, truth = example(2)
    a = score(p, p, truth)
    assert a == (3, ["gather", "seam_equal", "seam_equal"], True)
    assert score(p, reorder(p), truth) == a
