import math

import numpy as np
import pytest
from probe_vertex_amount import replace_ratio


def test_amount_is_read_on_original_side_even_if_logits_prefer_equality():
    z = np.zeros((4, 10))
    z[:, 0] = 9
    z[:, 8] = math.log(1.6)
    z[:, 9] = math.log(1.8)
    roles = [0, ["ease", 0, 0.05], ["gather", 0, 1.1], ["gather", 1, 1.2]]
    out = replace_ratio(roles, z)
    assert out[:2] == [0, 0]
    for i in (0, 1):
        assert out[2 + i][:2] == ["gather", i]
        assert out[2 + i][2] == pytest.approx(1.6 + 0.2 * i)
    with pytest.raises(ValueError):
        replace_ratio(roles, z[:2])
