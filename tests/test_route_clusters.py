import numpy as np
import pytest
from cluster_plan_rules import cluster

from experiments.structure.route_clusters import overlap, stable


def test_identical_marginals_can_hide_different_changes():
    z = overlap([-1, 1, 0], [0, -1, 1])
    assert sum(r["designs"] for r in z if r["small"] == r["wide"]) == 0
    assert sum(r["designs"] for r in z) == 3
    with pytest.raises(ValueError):
        overlap([1], [])


def test_single_structure_cannot_support_stability():
    (z,) = cluster(["a", "a", "b", "c"], np.array([[1], [1], [0], [0]]))
    assert z["groups"] == 3 and z["leave_min"] == 0 and not stable(z)
    (z,) = cluster(["a", "b", "c"], np.ones((3, 1)))
    assert stable(z)


def test_zeros_fail():
    assert not stable({"lo_ppm": 0, "leave_min": 1})
    assert not stable({"lo_ppm": 2, "leave_min": 0})
