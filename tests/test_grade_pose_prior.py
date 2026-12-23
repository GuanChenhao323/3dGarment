from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.structure import grade_pose_prior as grade


def test_only_compare_same_seams():
    assert grade.transitions({"x": 0, "y": 1, "z": 1}, {"x": 1, "y": 0, "w": 1}) == (
        2,
        1,
        1,
    )


def test_only_valid_motion():
    panel = SimpleNamespace(vertices=np.ones((2, 2)), sync_edges=lambda: None)
    p = SimpleNamespace(panels={"a": panel})
    p.copy = lambda: deepcopy(p)
    y = grade.restore(p, {"a": [[2, 1], [-2, -1]]})
    assert np.allclose(panel.vertices, 1) and np.allclose(
        y.panels["a"].vertices, [[3, 2], [-1, 0]]
    )
    for v in ([[3, 1], [-3, -1]], [[1, 0], [0, 0]]):
        with pytest.raises(ValueError):
            grade.restore(p, {"a": v})
