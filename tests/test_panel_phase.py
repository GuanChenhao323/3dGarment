import numpy as np
import pytest
from panel_phase import PHASES, differences, shift

from sewable.eval.metrics import resample_closed


def test_shift_by_fraction_of_grid():
    x = np.array([[0.0, 0], [4.0, 0], [4.0, 4], [0.0, 4]])
    expected = resample_closed(x)
    assert np.array_equal(shift(x, len(expected), 0), expected)
    assert shift(x, 4, 0.25) == pytest.approx(
        np.array([[1.0, 0], [4, 1], [3, 4], [0, 3]])
    )
    with pytest.raises(ValueError):
        shift(x, 4, 1)


def test_no_union_as_score():
    seq = [
        {"phase": p, "order": i % 2, "matched": int(i == 1), "complete": int(i == 1)}
        for i, p in enumerate(PHASES)
    ]
    assert differences(seq, 4) == {
        "panel_change": 1,
        "count_change": 1,
        "gain": 1,
        "loss": 0,
    }
    assert differences(seq, 3) == {
        "panel_change": 1,
        "count_change": 0,
        "gain": 0,
        "loss": 0,
    }
    seq[0]["complete"] = 1
    assert differences(seq, 4)["loss"] == 1
    with pytest.raises(ValueError):
        differences(seq[:-1], 1)
