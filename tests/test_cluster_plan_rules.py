import numpy as np
from cluster_plan_rules import category, cluster


def test_side_reversal_breaks_identity():
    a = [[["x", 0], ["y", 1]]]
    assert category(1, 1, a, a) == "same"
    assert category(1, 1, a, [a[0][::-1]]) == "different"
    assert category(0, 0, a, a) == "neither"


def test_remove_whole_graph():
    z = cluster(["t", "u", "t", "t", "v"], np.array([[1], [-1], [0], [1], [0]]))[0]
    assert z["groups"] == 3 and z["largest"] == 3
    assert z["leave_min"] == -1 and z["leave_max"] == 2
    assert z["positive"] == z["negative"] == 1
    assert z["delta_ppm"] == 200000 and z["equal_ppm"] == -111111
