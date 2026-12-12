import numpy as np
import pytest
from solve_modal_gather import fixed, mode


def test_mode():
    t = np.array(
        [[1, 0], [3, np.log(1.1)], [4, np.log(1.1)], [3, np.log(1.3)]], np.float32
    )
    assert mode(t) == (1.1, 2, 3)
    with pytest.raises(ValueError):
        mode(t[2:])


def test_direction_only():
    c = [0, ["ease", 0, 0.04], ["gather", 1, 1.5], ["gather", 0, 1.2]]
    assert fixed(c, 1.1) == [0, 0, ["gather", 1, 1.1], ["gather", 0, 1.1]]
    assert c[-1][-1] == 1.2
