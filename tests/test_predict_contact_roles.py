import numpy as np

from experiments.structure.predict_contact_roles import learn, pack, select, unpack


def test_marginal_need_not_be_the_best_state():
    menu = [(), (0,), (1,)]
    x = select(
        menu,
        {(): 1, (0,): 2, (1,): 3},
        np.array([[0.4, 0.35, 0.25], [0.2, 0.2, 0.6]]),
        0,
    )
    assert x == {"joint": (), "count": (0,), "mode": (1,), "shift": (1,)}


def test_absence_conditioning():
    rows = [(("x", "y"), {("x", "y"): (0,)}), (("x",), {}), (("x", "y"), {})]
    fit = learn(np.eye(4), rows)
    menu, frequency, values = fit["x", "y"]
    assert menu == [(), (0,)] and frequency[()] == 1 and np.allclose(values, 0.5)
    assert unpack(pack(*rows[0])) == rows[0]


def test_marginal_fit_commutes_with_indicator_summation():
    from experiments.structure.conditional_contact_images import ridge

    rng = np.random.default_rng(48)
    points = rng.normal(size=(30, 7))
    kernel = points @ points.T
    states = [(), (0,), (1,), (0, 0), (1, 4)]
    indices = np.arange(25) % len(states)
    samples = [(("a", "b"), {("a", "b"): states[i]} if i else {}) for i in indices]
    menu, _, score = learn(kernel, samples)["a", "b"]
    lengths = np.array([len(states[i]) for i in indices])
    collapsed = ridge(kernel, len(indices), np.arange(len(indices)), np.eye(3)[lengths])
    marginal = score @ np.eye(3)[[len(v) for v in menu]]
    assert np.allclose(collapsed, marginal, atol=1e-10)
