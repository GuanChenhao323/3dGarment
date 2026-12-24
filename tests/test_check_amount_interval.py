import numpy as np
import pytest

from experiments.structure.check_amount_interval import band, diagnostic, replay


def test_one_factor_bounds():
    a = ({"q": 1.5}, [1.1, 1.5], 1.8, 180)
    b = ({"q": 2.0}, [1.1, 2.0], 2.4, 240)
    d = diagnostic([a, b], "q")
    assert d["increase"] == d["one_factor"] == d["many_misses"] == 1
    assert d["inside"] == d["mixed"] == 0
    c = ({"q": 2.0}, [1.1, 2.0], 1.8, 180)
    d = diagnostic([a, c], "q")
    assert d["mixed"] == 1 and d["one_factor"] == 0
    assert diagnostic([c], "q")["decrease"] == 1
    assert band(1.8, 0) == (1.1, 3.0)
    with pytest.raises(ValueError):
        band(1.2, -1)


def test_width_four_is_blind_to_last_two():
    p = {
        "net.0.weight": np.ones((1, 7)),
        "net.0.bias": np.zeros(1),
        "net.2.weight": np.zeros((4, 1)),
        "net.2.bias": np.log([2, 1, 1, 1]),
    }
    for q in [1.1, 3.0]:
        assert replay(p, [2.0, 1.1, 1.2, 1.3, q, q, 0.4, 0.3, 1.0], 4) == pytest.approx(
            7.6 / 5
        )
