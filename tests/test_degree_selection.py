import numpy as np
import pytest

from experiments.structure.select_degree_plans import ARMS, Selector


def test_mixture_of_distributions_and_per_key_scores():
    s = Selector([(1,), (2,), (1, 2)], [[[], [1, 0]], [[], [1]], [[], [[0, 0]]]])
    # Both panels present with probabilities .9 and .1 in models one and two.
    x = np.log([[[1, 9, 1, 9, 1, 4]], [[9, 1, 9, 1, 1, 4]]])
    loss, cdf = s.forecast(x)
    np.testing.assert_allclose(cdf[0], [[0.41, 0.59], [0.41, 0.59]])
    np.testing.assert_allclose(loss[0], -np.log([0.3, 0.3, 0.3, 0.3, 0.2, 0.8]))
    picks = np.zeros((len(ARMS), 3), dtype=int)
    picks[1] = 1
    r = s.choose(picks, loss[0], cdf[0])
    assert r["select"]["structure"] == "repeat" and r["select"]["joint"] == "repeat"
    assert r["distinct"] == 2
    assert r["costs"]["profile"][0] == pytest.approx(2 * (0.41**2 + 0.59**2))
    assert r["costs"]["profile"][1] == pytest.approx(r["costs"]["profile"][0])
    picks[1] = 0
    assert set(s.choose(picks, loss[0], cdf[0])["select"].values()) == {"height"}
    picks[0, 0] = -1
    with pytest.raises(ValueError):
        s.choose(picks, loss[0], cdf[0])


def test_presence_distinct_from_sewn_and_loop():
    s = Selector([(1,), (1, 1)], [[[], [0], [1, 1]], [[], [[0, 1]]]])
    _, cdf = s.forecast(np.log([[[2, 3, 5, 1, 1]]]))
    np.testing.assert_allclose(cdf[0, :, 0], [0.2, 0.5, 0.5])
