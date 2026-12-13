import math

import pytest
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN
from partial_order_mass import mass


def test_duplicate_starts_and_long_log_scores():
    t = [OPEN + 3, FREE, FREE, NEXT, FREE, CLOSE, FREE, END]
    v = mass({"actions": t, "logp": -800}, ([-100, 0], [[-100, 0], [-100, 0]]))
    assert v["n"] == 2 and v["value"] == pytest.approx(-100 + math.log(2) / 8)
    with pytest.raises(ValueError):
        mass({"actions": t, "logp": -800}, ([-100, 0], [[-90, 0], [-100, 0]]))
