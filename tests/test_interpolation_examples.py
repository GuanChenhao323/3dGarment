import numpy as np
import pytest

from experiments.structure.interpolation_examples import (
    calibration,
    features,
    model,
    pair,
)


def test_split_and_table():
    assert sum(map(calibration, range(10000))) == 2000
    assert sum(map(calibration, range(128))) == 26
    z = features([1.3] * 6, 120, 0, 32)
    assert len(z) == 9 and z[-2:] == [0, 0.5]
    with pytest.raises(ValueError):
        features([1.3] * 6, 120, -1, 32)


def test_correct_order_and_fold():
    g = np.ones(3)
    x = np.zeros((12, 7))
    b = model.Bank(
        [("a", g, i, np.log(1.5)) for i in range(1, 10) if not calibration(i)], x
    )
    n, v = pair(b, b, "a", g, 0, 1.7)
    assert n == 8 and v == pytest.approx([1.7, 1.1, 1.5, 1.5, 1.5, 1.5])
    with pytest.raises(ValueError):
        pair(b, b, "a", g, 1, 1.7)
