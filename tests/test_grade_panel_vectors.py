import pytest
from grade_panel_vectors import changes


def test_shape_shift_and_turn():
    x = [[0, 0], [10, 0], [0, 10]]
    p = {"verts": [[100, 20], [110, 20], [100, 30]]}
    z = {
        "drawing": {"status": "ok", "geometry": {"panels": [p]}},
        "start": x,
        "vectors": [[10, 0], [-10, 10], [0, -10]],
        "shift_um": 0,
    }
    a = changes(z)
    assert a["flips"] == a["centered_um"] == a["change_um"] == a["open_um"] == 0
    p["verts"].reverse()
    assert changes(z)["flips"] == 1
    z["vectors"].pop()
    with pytest.raises(ValueError):
        changes(z)


def test_no_geometry():
    assert changes({"drawing": {"status": "limit"}}) is None
