import pytest

from experiments.structure.conditional_cells import same


def test_visual_change_only():
    a = {
        "stitch": 4,
        "n": 50,
        "side": 1,
        "values": {
            "geometry": 1.4,
            "original": 1.45,
            "lookup": 1.46,
            "fixed": 1.1,
            "image": 1.5,
            "rotated": 1.51,
        },
    }
    b = {**a, "values": {**a["values"], "image": 1.34, "rotated": 1.72}}
    same([a], [b])
    for field in ("stitch", "n", "side"):
        with pytest.raises(ValueError):
            same([a], [{**b, field: 0}])
    with pytest.raises(ValueError):
        same([a], [{**b, "values": {**b["values"], "geometry": 1.41}}])
    with pytest.raises(ValueError):
        same([a], [])
