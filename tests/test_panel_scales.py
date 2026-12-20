import numpy as np
import pytest
from plan_panel_scales import (
    choose,
    compact,
    minimum_motion,
    parse_output,
    reach,
    resize,
)

from tests.test_free_boundary_lengths import sample


def test_need_scale():
    p, ops = sample()
    for v in p.panels.values():
        v.vertices *= 1.6
        v.sync_edges()
    assert minimum_motion(p, ops, "reserve")[0] > 10
    a = choose(p, ops)
    assert 0 < a["peak"] <= 10.00001
    b = choose(p, ops, a["sum"])
    assert b["sum"] <= a["sum"] + 1e-5
    for k, v in p.panels.items():
        v.vertices *= 1 + a["delta"][k]
        v.sync_edges()
    assert minimum_motion(p, ops, "reserve")[0] < 10
    for v in p.panels.values():
        v.vertices *= 5
        v.sync_edges()
    assert choose(p, ops) is None


def test_center_and_offsets():
    d = {
        "name": "a",
        "verts": [[10.0, 10.0], [110.0, 10.0], [110.0, 110.0], [10.0, 110.0]],
        "edges": [
            ["quad", [0, 10]],
            ["arc", 8],
            ["cubic", [-15, 5], [20, 1]],
            ["line"],
        ],
    }
    g = {
        "meta": {"n_panels": 1, "n_stitches": 1},
        "panels": [d],
        "stitches": [[["a", 0], ["a", 2], 0]],
    }
    z = resize(g, {"a": 0.05})
    assert np.mean(z["panels"][0]["verts"], axis=0) == pytest.approx([60, 60])
    assert d["edges"][1][1] == 8

    def panel(obj):
        return parse_output(compact(obj), "geometry")[0].panels["a"]

    p, q = panel(g), panel(z)
    assert reach(q) == pytest.approx(1.05 * reach(p))
    for e, f in zip(p.edges, q.edges, strict=True):
        assert f.length() == pytest.approx(1.05 * e.length())
        for t in np.linspace(0, 1, 21):
            assert abs(f.point(t) - e.point(t)).sum() <= reach(p) * 0.05 + 1e-6
    with pytest.raises(ValueError):
        resize(g, {"a": 0.11})
