import math

import pytest
from check_joint_choices import reconstruct


def test_reversed_order_keeps_emitted_side():
    selected = [(("a",), (0, 1), 1), (("b",), (1, 0), 2), (("a", "b"), ((1, 0, 3),), 3)]
    bank = [[], [], [], [([0], [0], 3), ([6], [math.log(1.5)], 1)]]
    sizes, ops = reconstruct(selected, bank, [0, 1, 2, 3], [0, 0, 0, 0, 1])
    assert sizes == {"a": 2, "b": 2}
    assert ops == {(("b", 0), ("a", 1), 1): (["gather", 1, 1.5], 0)}
    with pytest.raises(ValueError):
        reconstruct(selected[1:], bank, [0, 1, 2, 3], [0, 0, 0, 0, 1])
