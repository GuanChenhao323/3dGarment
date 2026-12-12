import numpy as np
import pytest

pytest.importorskip("torch")
from anonymous_pattern import SCALE
from predict_slots import assemble, combine
from score_stitch_program import parse_output

from sewable.gen.stitch_program import compact


def test_two_addresses_one_directed_code():
    a = np.zeros(10)
    b = np.zeros(10)
    a[3] = b[4] = 5
    a[8] = b[9] = np.log(1.5)
    assert combine(a, b) == ["gather", 0, 1.5]
    assert combine(b, a) == ["gather", 1, 1.5]


def test_draw():
    x = np.zeros((6, 18))
    x[:, 4:6] = np.arcsinh(np.array([[0, 0], [100, 0], [0, 80]] * 2) / SCALE[:2])
    g = assemble([3, 3], [(0, 4), (1, 2)], [1, 0], x)
    assert g["stitches"] == [
        [["p000", 0], ["p001", 1], 1],
        [["p000", 1], ["p000", 2], 0],
    ]
    assert len(parse_output(compact(g), "geometry")[0].stitches) == 2
