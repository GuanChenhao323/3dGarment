import numpy as np
import pytest
from bounded_ease import guarded, halfspaces, lengths, weights
from free_boundary_lengths import decode, restore

from tests.test_free_boundary_lengths import sample


def test_panel_freedom():
    ops = [["ease", ("a", 0), ("b", 0), 0.1], ["ease", ("c", 0), ("d", 0), 0.1]]
    start = np.array([[100.0, 100.0], [100.0, 100.0]])
    end = np.array([[110.0, 100.0], [102.0, 100.0]])
    g, l = [weights("abcd", ops, start, end, flag) for flag in (False, True)]
    assert list(g.values()) == pytest.approx([0.299] * 4)
    assert l["a"] == pytest.approx(0.299)
    assert l["c"] == pytest.approx(1.0)


def test_same_panel_and_directed_guard():
    ops = [["ease", ("a", 0), ("a", 1), 0.2]]
    w = weights("a", ops, np.array([[105.0, 100.0]]), np.array([[115.0, 109.0]]), True)
    assert w["a"] == pytest.approx(0.0)
    w = weights("a", ops, np.array([[105.0, 100.0]]), np.array([[101.0, 105.0]]), True)
    assert w["a"] == pytest.approx(7.99 / 9)


@pytest.mark.parametrize("local", [True, False])
def test_replay(local):
    p, ops = sample()
    direct = [["ease", ops[0][2], ops[0][1], 0.25], ops[1]]
    left, a = decode(p, ops, turn=True, interior=False)
    _, b = decode(p, direct, turn=True, interior=True)
    s, t = guarded(p, direct, a, b, local)
    after = lengths(restore(p, **s), direct)
    assert 0 <= t["scale"] <= 1
    for j, x, y, h in halfspaces(direct, lengths(left, direct)):
        assert x * after[j, 0] + y * after[j, 1] <= h + 1e-6
