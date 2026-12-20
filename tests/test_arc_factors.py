import numpy as np
from audit_arc_factors import direct, mix


def test_invariants():
    a = np.array([[4, 1], [6, 4], [6, 0]])
    b = np.array([[6, 3], [12, 5], [2, 2]])
    scale = mix(a, b, 1, 0)
    ratio = mix(a, b, 0, 1)
    np.testing.assert_allclose(scale[:2].prod(1), b[:2].prod(1))
    np.testing.assert_allclose(scale[:2, 0] / scale[:2, 1], a[:2, 0] / a[:2, 1])
    np.testing.assert_allclose(ratio[:2].prod(1), a[:2].prod(1))
    np.testing.assert_allclose(ratio[:2, 0] / ratio[:2, 1], b[:2, 0] / b[:2, 1])
    np.testing.assert_allclose(mix(ratio, b, 1, 0)[:2], b[:2])
    np.testing.assert_allclose(scale[-1], a[-1])


def test_held_arcs_do_not_imply_correct_instruction():
    a = np.array([[120, 100]])
    assert direct(a, [[{"t": 1.2, "y": 100}]]) == 1
    assert direct(a, [[{"t": 1.3, "y": 100}]]) == 0
