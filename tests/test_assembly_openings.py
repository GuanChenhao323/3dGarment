from types import SimpleNamespace

import numpy as np
from audit_assembly_openings import describe, highest, loops, winding


def test_axis_and_orientation():
    p = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]])
    assert winding(p) == winding(p[::-1]) == 1
    assert winding(p + 2) == 0
    assert winding(p + 1) is None
    assert winding(p + [0, 1]) is None


def test_cylinder_two_openings_and_unclosed_seam():
    x = np.array(
        [
            [a, y, b]
            for y in (10, 20)
            for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1), (3, 1))
        ],
        float,
    )
    mesh = SimpleNamespace(
        faces=[[i, i + 1, i + 5] for i in range(4)]
        + [[i + 1, i + 6, i + 5] for i in range(4)],
        seam_pairs=[np.array([[0, 4], [5, 9]])],
        rest_2d=np.array([[i % 5, i // 5] for i in range(10)]),
    )
    ids = np.arange(10)
    assert loops(mesh, ids) is None
    ids[[4, 9]] = [0, 5]
    groups, length, n = highest(mesh, ids, x)
    assert n == 2 and length == 4
    v = describe(x, groups, 0)
    assert v["gap"] == 1 and v["turns"] == 1 and v["height"] == 20
    assert not v["below"] and describe(x, groups, 21)["below"]
    mesh.seam_pairs = [np.array([[0, 4], [6, 9]])]
    assert loops(mesh, ids) is None


def test_no_opening_is_unknown():
    v = describe(np.zeros((3, 3)), [], 0)
    assert v["height"] is None and v["turns"] is None and not v["below"]
