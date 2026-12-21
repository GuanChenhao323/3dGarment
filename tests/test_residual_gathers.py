import numpy as np

from experiments.structure import residual_gathers as s


def test_intercept_press():
    rng = np.random.default_rng(32)
    x = rng.normal(size=(11, 5))
    k = x @ x.T
    y = rng.normal(size=(11, 3)) + 7
    mu, errors = s.fit(k, k, y)
    assert np.allclose((y - mu).sum(0), 0)
    for j in range(len(y)):
        keep = np.arange(len(y)) != j
        # Solve the augmented system independently after removing one row.
        a = np.ones((11, 11))
        a[:-1, :-1] = k[keep][:, keep] + np.eye(10) * 0.05
        a[-1, -1] = 0
        coeff = np.linalg.solve(a, np.vstack([y[keep], np.zeros((1, 3))]))
        assert np.allclose(errors[j], y[j] - np.r_[k[j, keep], 1] @ coeff)


def test_joint_protects_a_whole_row():
    pop = np.array(
        [[1.1, 2.2]] * 3 + [[1.2, 1.1]] * 3 + [[1.1, 2.5]] * 2 + [[1.3, 1.1]] * 2
    )
    _, a, b = s.select(np.array([1.1, 1.1]), pop, np.full_like(pop, 200))
    assert list(a) == [1.1, 1.1]
    assert list(b) == [1.1, 2.2]


def test_directed_groups_keep_non_gathers_and_tied_values():
    st = [
        (("a", 0), ("b", 3), 0),
        (("b", 1), ("a", 1), 1),
        (("a", 2), ("b", 0), 0),
        (("a", 3), ("b", 2), 0),
    ]
    ops = [["gather", 0, 1.2], ["gather", 1, 1.3], ["ease", 1, 0.1], 0]
    keys = s.groups(st, ops)
    assert keys == {("a", "b"): [0, 1]}
    assert s.replace(ops, keys, list(keys), [1.4]) == [
        ["gather", 0, 1.4],
        ["gather", 1, 1.4],
        *ops[2:],
    ]
    assert ops[0][-1] == 1.2
    assert s.proposals({}, tuple(keys), [0], None, 100) == (0, {})
    assert s.proposals({}, (), [0], None, 100) == (0, {})


def test_joint_control_ties_to_marginal():
    y = np.full((16, 2), 1.5)
    _, a, b = s.select(np.full(2, 1.5), y, y * 120)
    np.testing.assert_array_equal(a, b)
    assert list(a) == [1.5, 1.5]
