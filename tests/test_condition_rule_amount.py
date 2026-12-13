import math

import numpy as np
import pytest
from condition_rule_amount import center, choose, observation, pool


def test_side_and_weighting():
    a = (3, math.log(1.3))
    b = (3, math.log(2.0))
    data = (
        [("else", (0, 0.0), (0, 0.0))] * 4
        + [("other", a, a)] * 2
        + [("other", b, b)]
        + [("same", b, b)] * 10
    )
    x, lab = pool(data, "same")
    assert len(x) == 7
    result = choose(x, lab, observation([100, 200], 1), 1)
    assert result["amount"]["program"] == 0
    assert result["joint"]["program"] == ["gather", 1, 2.0]
    assert observation([20, 20.5], 1) == 0
    with pytest.raises(ValueError):
        observation([-3, 4], 0)


def test_conditional_median():
    assert center(np.array([2.0, 3.0, 1.0, 4.0]), np.zeros(4)) == 2.5
    assert center(np.array([0.0, 1.0, 2.0]), np.array([5000.0, 4000.0, 2000.0])) == 2.0
    a, b = (3, math.log(1.3)), (3, math.log(2.0))
    x, y = pool([("a", a, a), ("b", a, a), ("c", b, b)], "none")
    assert choose(x, y, math.log(2.0), 0)["amount"]["program"] == ["gather", 0, 2.0]
