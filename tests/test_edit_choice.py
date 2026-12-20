import numpy as np
from scipy.optimize import check_grad

from experiments.structure.train_edit_choice import COLUMNS, fit, objective, select


def test_ragged_likelihood():
    x = np.random.default_rng(5).normal(size=(7, 3))
    y = np.array([1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    f = objective(x, y, np.array([0, 2, 7]))
    assert check_grad(lambda w: f(w)[0], lambda w: f(w)[1], np.ones(3)) < 1e-5
    assert np.isclose(f(np.zeros(3))[0], np.log(2) + np.log(5))


def test_exclude_empty_and_constant_lists():
    x = np.zeros((3, len(COLUMNS)))
    x[1, -1] = 1
    y = np.array([0, 1, 0])
    data = [(x, y), (x, np.zeros(3)), (x, np.ones(3))]
    full = fit(data, "fullscore")
    assert full["lists"] == 1 and select(x, full) == 1
    assert select(x, fit(data, "planner")) == 0


def test_keep_term_can_only_switch_original():
    from experiments.structure.evaluate_edit_choice import no_keep

    x = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 2.0]])
    w = {"weights": [3.0, 1.0]}
    assert select(x, w) == 0
    assert no_keep(x, w) == 2
    assert np.array_equal(w["weights"], [3.0, 1.0])
