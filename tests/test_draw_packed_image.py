import numpy as np

from experiments.structure import draw_packed_image as draw


def test_geometry_and_commands_are_aligned():
    ends = np.array([-1, -1, 1, -1, -1, 1])
    roles = np.eye(3)[[2, 0, 0, 0, 1, 0]]
    flags = np.eye(2)[[0, 0, 0, 0, 1, 0]]
    kind = np.eye(4)[[0, 1, 2, 1, 0, 0]]
    x = np.zeros((6, 14))
    x[4, 0] = np.arcsinh(2)
    rule = np.eye(5)[[0, 0, 0, 0, 4, 0]]
    v = np.zeros((6, 4))
    v[4, 3] = np.log(1.5)
    row = [
        np.zeros(320),
        np.array(6),
        np.ones(6, dtype=bool),
        ends,
        roles,
        flags,
        kind,
        x,
        rule,
        v,
        np.zeros((6, 6)),
    ]
    a, b = [draw.decode(row, p) for p in (False, True)]
    assert a["drawing"] == b["drawing"]
    assert a["plan"]["operations"] == [0]
    assert b["plan"]["operations"] == [["gather", 1, 1.5]]
    assert b["plan"]["stitches"] == [[["p001", 1], ["p000", 0], 1]]
    assert np.isclose(b["drawing"]["panels"][1]["verts"][1][0], 240)
    assert b["drawing"]["panels"][0]["edges"][2][0] == "cubic"
