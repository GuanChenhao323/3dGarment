from collections import Counter
from math import sqrt

import numpy as np
from generate_inventory_plans import METHODS, Readout, choose, pair_edits
from visual_gather_votes import weights


def test_bag_product_including_outside_vocabulary():
    rows = [[0, 1, 1], [0, 0, 1], [1, 1, 1]]
    w = np.array([[0.3, -0.5], [0.6, 1.1], [0.1, 0.4]])
    model = Readout(rows, {0: 0, 1: 1}, w)
    bag = [0, 0, 1, 1, 1, 1, 2, 2]
    sim = [(Counter(bag) & Counter(v)).total() / sqrt(len(v) * len(bag)) for v in rows]
    assert np.allclose([model.score(bag, i) for i in (0, 1)], np.array(sim) @ w)


def test_dual_equals_direct_supervision():
    rng = np.random.default_rng(44)
    x = rng.normal(size=(8, 3))
    q = rng.normal(size=(4, 3))
    y = rng.normal(size=(8, 7))
    xc = x - x.mean(0)
    v = np.linalg.solve(xc.T @ xc + np.eye(3), xc.T @ (y - y.mean(0)))
    assert np.allclose(weights(x, q).T @ y, (q - x.mean(0)) @ v + y.mean(0))


def test_disjoint_changes_and_fixed_ties():
    a = ((1, 2), (2, 4))
    b = ((2, 5),)
    c = ((3, 10),)
    assert list(pair_edits([a, b, c])) == [a + c, b + c]
    p = [{"cost": v, "scores": dict.fromkeys(METHODS, 0.0)} for v in (0, 3, 2)]
    assert not any(choose(p).values())
    p[1]["scores"]["anonymous"] = p[2]["scores"]["anonymous"] = 1.0
    assert choose(p)["anonymous"] == 2
