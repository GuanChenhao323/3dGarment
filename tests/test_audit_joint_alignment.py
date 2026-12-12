import pytest
from audit_joint_alignment import alternatives, assign


def obj(a, b):
    return {
        "meta": {"n_panels": 2, "n_stitches": 1},
        "panels": [{"name": k, "edges": [1] * 3, "verts": [0] * 3} for k in (a, b)],
        "stitches": [[[a, 1], [b, 2], 1]],
    }


def test_direction_ambiguity():
    source = dict(obj("p", "q"), relations=[["gather", 0, 1.5]])
    n, c = alternatives(source, obj("x", "y"))
    assert n == 1 and len(c[0, 0]) == 2
    source["relations"] = [0]
    assert len(alternatives(source, obj("x", "y"))[1][0, 0]) == 1


def test_assignment():
    assert assign(2, {(0, 0): 1, (0, 1): 0, (1, 0): 0, (1, 1): 0})[0] == 0
    with pytest.raises(ValueError):
        assign(2, {(0, 0): 0, (1, 0): 0})
