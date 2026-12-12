import numpy as np
import pytest
from audit_vertex_feasibility import best_pair, bound, certificates


def test_joint_only():
    r = [(0, 8.0, {"x": (1.0, 0.0)}, 1.0), (1, 9.0, {"x": (-1.0, 0.0)}, 1.0)]
    chord, single, proof = certificates(r)
    assert not chord and not single and proof["t"] == 0.5 and proof["mm"] == 8.5
    r[1] = (1, 9.0, {"y": (-1.0, 0.0)}, 1.0)
    assert certificates(r)[2] is None


def test_breakpoints():
    rng = np.random.default_rng(20261213)
    for _ in range(20):
        a, b = [
            (i, 12.0, {j: tuple(rng.normal(size=2)) for j in range(4)}, 9.0)
            for i in range(2)
        ]
        value, t = best_pair(a, b)
        scan = max(bound(a, b, u) for u in np.linspace(0, 1, 1001))
        assert value >= scan - 1e-8 and value - scan < 0.15
        assert bound(a, b, t) == pytest.approx(value)


def test_single_edge_and_internal_cancellation():
    assert certificates([(0, 15.0, {"a": (1.0, 0.0)}, 2.0)]) == ([], [0], None)
    assert certificates([(0, 25.0, {"a": (1.0, 0.0)}, 2.0)]) == ([0], [0], None)
