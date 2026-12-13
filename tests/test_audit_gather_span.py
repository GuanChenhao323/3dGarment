import pytest
from audit_gather_span import endpoints, region, splice


def test_local():
    a, b = ("a", 4), ("b", 1)
    sizes = {"a": 5, "b": 5}
    touched = endpoints(a, sizes) | endpoints(b, sizes)
    pred = {(a, b): ["gather", a, b, 1.1]}
    assert region(["gather", a, b, 1.7], sizes, pred, touched) == "other"
    assert region(["gather", b, a, 1.1], sizes, pred, touched) == "wrong_role"
    assert (
        region(["seam_equal", ["a", 0], ["b", 3]], sizes, pred, touched) == "neighbor"
    )
    assert region(["seam_equal", ["a", 1], ["a", 2]], sizes, pred, touched) == "remote"
    assert region(["seam_equal", a, b], sizes, {}, set()) == "absent"
    base = {"stitches": [], "panels": [{"name": "a", "verts": [0] * 5}]}
    new = {"stitches": [], "panels": [{"name": "a", "verts": [1] * 5}]}
    assert splice(base, new, touched)["panels"][0]["verts"] == [1, 0, 0, 0, 1]
    assert base["panels"][0]["verts"] == [0] * 5
    with pytest.raises(ValueError):
        splice(base, {**new, "stitches": [1]}, touched)
