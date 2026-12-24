import numpy as np

from experiments.structure.support_collision import compare, directed, flags


def test_phase_is_not_displacement():
    p = np.array([[0.0, 0.0], [13.0, 0.0], [13.0, 11.0], [0.0, 11.0]])
    q = np.roll(p, 1, axis=0)
    r = compare(p, q)
    assert r == compare(q, p)
    assert flags(r)["phase"] and r["support"] < 1e-8


def test_segment_endpoints_and_zero_length():
    p = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 0.0]])
    assert directed(np.array([[1.0, 2.0], [5.0, 0.0]]), p) == 2.5


def test_inward_notch():
    p = np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]])
    q = np.insert(p, 1, [50.0, 40.0], axis=0)
    assert flags(compare(p, q))["outline_only"]


def test_separation_threshold():
    z = {"support": 1.0, "segment": 1.0, "chamfer": 0.1}
    assert flags(z)["small"] and not flags(z)["support_large"]
    z["segment"] = 1e-6
    assert flags(z)["negligible"] and not flags(z)["phase"]
