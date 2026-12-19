import numpy as np
from released_waist import TemporaryWaist, proceed, retained


def test_release_at_sixty_and_halfspace_only():
    x = np.array([[1.0, 1.0, 3.0], [0.0, 1.5, 1.0], [0.0, 0.0, 2.0]])
    op = TemporaryWaist([0, 0, 1], 1100, 2)
    op.initialize(None, x)
    for k in range(120):
        z = op.accept(x.copy())
        assert np.isclose(z[0, 1], min(1.1, 1 + (k + 1) * 0.005))
        np.testing.assert_array_equal(z[1:], x[1:])
        np.testing.assert_array_equal(z[:, [0, 2]], x[:, [0, 2]])
    np.testing.assert_array_equal(op.accept(x.copy()), x)
    assert op.active == 120 and op.calls == 121


def test_retention_and_gate():
    assert retained({"height": 940, "turns": 1}, 940)
    assert not retained({"height": 939, "turns": 1}, 940)
    assert not retained({"height": 1200, "turns": None}, 940)
    a = {"frame": "239", "retained": 1, "n": 7, "whole_loss": 4, "completed": 7}
    assert not proceed([a, {**a, "retained": 2}])
    assert not proceed([a, {**a, "retained": 3, "whole_loss": 5}])
    assert proceed([a, {**a, "retained": 3}])
