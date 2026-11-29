from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip(
    "assets.bodies.body_params",
    reason="Requires native garment experiment dependencies",
)
from anchor_cap_repairs import anchored
from sewable.core.geometry import Line
from sewable.core.pattern import Panel, Pattern, Stitch


def panel(name, span):
    xy = np.array([[0.0, 0.0], [span, 0.0], [0.0, 12.0]])
    ep = [(0, 1), (1, 2), (2, 0)]
    return Panel(name, xy, ep, [Line(xy[i], xy[j]) for i, j in ep])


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
