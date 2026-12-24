import pytest

from experiments.structure.draw_sewn_spacing import ARMS, unchanged


def test_non_vertex():
    g = {"panels": [{"name": "p", "verts": [[0, 1]]}], "stitches": []}
    o = {"status": "ok", "geometry": g}
    updated = {
        "status": "ok",
        "geometry": {**g, "panels": [{"name": "p", "verts": [[0, 2]]}]},
    }
    unchanged(o, updated)
    with pytest.raises(ValueError):
        unchanged(o, {"status": "ok", "geometry": {**g, "stitches": [1]}})
    assert ARMS == ("free", "chord", "spacing")
