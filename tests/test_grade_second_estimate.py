import numpy as np
import pytest

from experiments.structure import grade_second_estimate as m


def test_gate():
    p = dict.fromkeys(m.FIELDS, 100)
    c = {**p, "cut": 70, "broken": 75, "saved": 75}
    index = {
        (k, s): v
        for k in m.src.ARMS
        for s, v in (("projected", p), ("cut", c), ("advice", c))
    }
    assert m.decide(index, "cut") and not m.decide(index, "advice")
    index["program", "advice"] = {**c, "broken": 74}
    assert m.decide(index, "advice")
    index["geometry", "advice"] = {**c, "saved": 74}
    assert not m.decide(index, "advice")


def test_pairing_and_rejections():
    with pytest.raises(ValueError):
        m.merge(None, {"x": 0}, None)
    assert not m.vector(None, "cut").any()
    x = {
        "choice": {"advice": 1, "cut": 0},
        "values": {"projected": [2], "minimum": [3]},
    }
    np.testing.assert_array_equal(m.vector(x, "cut"), [2])
    np.testing.assert_array_equal(m.vector(x, "advice"), [3])
    with pytest.raises(ValueError):
        m.tables([])
