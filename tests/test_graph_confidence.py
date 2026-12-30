import numpy as np
import pytest

from experiments.structure.graph_confidence import layout_scores


def test_all_slots_include_absence_and_ignore_constants():
    dist = np.tile([4, 7, 10, 3, 4], (5, 1))
    plans = {
        "a": {"actions": [1], "picks": [0, 0]},
        "b": {"actions": [1], "picks": [1, 2]},
        "fail": {},
    }
    offsets = np.array([0, 2, 5])
    out = layout_scores(plans, offsets, dist)
    assert out == {"pick": "a", "support": {"a": 14, "b": 11}}
    assert layout_scores(plans, offsets, dist + [2, 2, -2, -2, -2]) == out
    assert layout_scores(plans, offsets, dist * 0)["pick"] == "a"
    plans["b"]["picks"][1] = 3
    with pytest.raises(ValueError, match="bank"):
        layout_scores(plans, offsets, dist)
