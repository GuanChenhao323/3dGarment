from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip(
    "assets.bodies.body_params",
    reason="Requires native garment experiment dependencies",
)
from anchor_cap_repairs import (
    anchored,
    cuff_depth,
    select_span_candidate,
    sleeve_span_weights,
)
from sewable.core.geometry import Line
from sewable.core.pattern import Panel, Pattern, Stitch


def panel(name, span):
    xy = np.array([[0.0, 0.0], [span, 0.0], [0.0, 12.0]])
    ep = [(0, 1), (1, 2), (2, 0)]
    return Panel(name, xy, ep, [Line(xy[i], xy[j]) for i, j in ep])


def test_two_part_cuff_counts_flare_only_beyond_the_opposite_join():
    def strip(name, depth, flare):
        xy = np.array([[0.0, 0.0], [20.0, 0.0], [20.0 + flare, depth], [-flare, depth]])
        ends = [(0, 1), (1, 2), (2, 3), (3, 0)]
        return Panel(name, xy, ends, [Line(xy[a], xy[b]) for a, b in ends])

    pieces = {
        "band": strip("band", 8, 0),
        "skirt": strip("skirt", 12, 5),
        "back": strip("back", 8, 0),
    }
    seams = [Stitch(("band", 2), ("skirt", 0)), Stitch(("band", 1), ("back", 3))]
    raw = Pattern("cuff", pieces, seams)
    assert cuff_depth(raw, ("band", 0), set(), False) == 8
    assert cuff_depth(raw, ("band", 0), set(), True) == 20


def test_anchoring_preserves_cap_length_and_stationary_panel():
    cap = (("cap", 0), ("body", 0))
    neighbor = (("cap", 2), ("body", 2))
    raw = Pattern(
        "test",
        {"cap": panel("cap", 20), "body": panel("body", 12)},
        [Stitch(*cap), Stitch(*neighbor)],
    )

    def error(q):
        return abs(q.edge(neighbor[0]).length() - q.edge(neighbor[1]).length())

    mid = anchored(raw, [cap], False, False)
    axis = anchored(raw, [cap], True, False)
    adj = anchored(raw, [cap], False, True)
    both = anchored(raw, [cap], True, True)
    assert error(mid) > 0.1
    assert error(adj) < error(mid)
    assert error(axis) < 1e-8
    assert abs(both.panels["cap"].vertices[0, 0]) < 1e-8
    for q in (mid, axis, adj, both):
        assert abs(q.edge(cap[0]).length() - 12) < 1e-8
        assert np.array_equal(q.panels["body"].vertices, raw.panels["body"].vertices)
    assert raw.edge(cap[0]).length() == 20
    expanded = anchored(raw, [cap], True, True, target_lengths={cap[0]: 30.0})
    assert expanded.edge(cap[0]).length() == pytest.approx(30.0)
    assert error(expanded) < 1e-8
    assert np.array_equal(expanded.panels["body"].vertices, raw.panels["body"].vertices)
    assert raw.edge(cap[0]).length() == 20


def test_cuff_depth_adjusts_span_without_using_reference_geometry():
    xy = np.array([[0.0, 0.0], [90.0, 0.0], [70.0, -40.0], [0.0, -45.0]])
    ends = [(0, 1), (1, 2), (2, 3), (3, 0)]
    sleeve = Panel("sleeve", xy, ends, [Line(xy[a], xy[b]) for a, b in ends])
    cuff = panel("cuff", 10)
    pat = Pattern(
        "span", {"sleeve": sleeve, "cuff": cuff}, [Stitch(("sleeve", 3), ("cuff", 2))]
    )
    np.testing.assert_allclose(
        sleeve_span_weights(pat, ("sleeve", 1), None, False), [1.0, 0.0]
    )
    np.testing.assert_allclose(
        sleeve_span_weights(pat, ("sleeve", 1), 120, False), [0.7, 0.3]
    )
    np.testing.assert_allclose(
        sleeve_span_weights(pat, ("sleeve", 1), 120, True), [0.8, 0.2]
    )


def test_collateral_guard_preserves_matched_stitches_and_breaks_ties_by_order():
    cap = (("cap", 0), ("body", 0))
    neighbor = (("cap", 2), ("body", 2))
    raw = Pattern(
        "guard",
        {"cap": panel("cap", 40), "body": panel("body", 10)},
        [Stitch(*cap), Stitch(*neighbor)],
    )
    midpoint = anchored(raw, [cap], False, False)
    locked = anchored(raw, [cap], True, True)
    assert select_span_candidate(raw, [cap], [midpoint, locked]) is locked
    assert select_span_candidate(raw, [cap], [locked, raw]) is locked
