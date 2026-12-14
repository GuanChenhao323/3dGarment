import pytest
from intervene_contour_orbits import quantize, variants


def test_rounds_only_agreed_nonmodal_addresses():
    pairs = [[["a", i], ["b", i], 0] for i in range(3)]
    codes = [["gather", 0, 1.28], ["gather", 0, 1.61], 0]
    ops = [["gather", *p[:2], r] for p, r in zip(pairs, (1.1, 1.61, 2.1), strict=True)]
    plans, ids = variants(pairs, codes, ops[::-1])
    assert ids == [1]
    assert plans["exact"] == codes
    assert plans["rounded"] == [codes[0], ["gather", 0, quantize(1.61)], 0]
    assert plans["rounded"] != codes
    assert plans["roles"][-1] == ["gather", 0, 2.1]
    assert quantize(1.1) == pytest.approx(1.1)
    assert quantize(3) == pytest.approx(3)
