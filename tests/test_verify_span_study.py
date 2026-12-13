import pytest
from verify_span_study import distance


def drawing(vertices):
    return {
        "status": "ok",
        "geometry": {"panels": [{"name": "x", "verts": vertices}], "stitches": []},
    }


def test_distance_and_center():
    a = drawing([[0, 0], [4, 0], [0, 4]])
    b = drawing([[0, 0], [5, -2], [-1, 6]])
    c = drawing([[1, 0], [4, 0], [0, 4]])
    assert distance(a, b, True) == 3
    assert distance(a, c) == 1
    with pytest.raises(ValueError):
        distance(a, c, True)
