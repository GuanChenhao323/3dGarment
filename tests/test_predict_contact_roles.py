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
