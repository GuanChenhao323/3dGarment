import numpy as np

from experiments.structure.program_conflicts import depth, exchange


def test_joint_loss_and_touching_boxes():
    a = np.array([[0, 0], [0, 2], [2, 0], [2, 2]])
    best, _, cap = depth(a, a + 1)
    assert len(best) == 1 and cap == 2
    best, p, cap = depth(a, a + 2)
    assert len(best) == cap == 4 and p.tolist() == [2, 2]
    z = np.empty((3, 0))
    assert len(depth(z, z)[0]) == 3


def test_small_random_certificates():
    rng = np.random.default_rng(5)
    for _ in range(100):
        a = rng.integers(0, 7, (8, 4))
        best, _p, cap = depth(a, a + rng.integers(0, 6, a.shape))
        assert 0 < len(best) <= cap <= 8


def test_no_self_and_exchange():
    v = np.array([[1.0], [1.0], [2.0], [2.0]])
    x = np.repeat(np.eye(2), 2, axis=0)
    chosen, hits, mean, null = exchange(x, v, v, v, np.random.default_rng(8))
    assert chosen.tolist() == [1, 0, 3, 2] and hits == 4
    assert abs(null.mean() - mean) < 0.08 and mean == 4 / 3
