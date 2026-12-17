from types import SimpleNamespace

import numpy as np
from plan_presence_mass import bonus, scores


def test_best_active_matches_log_odds():
    z = np.array([0.0, -0.4, -0.4, 1000, 990.0])
    b = bonus(z, np.array([0, 3, 5]))
    np.testing.assert_allclose(b, [0, np.log(2), np.log(2), 0, 0])
    assert np.argmax(z[:3]) == 0 and np.argmax((z + b)[:3]) != 0


def test_no_cross_group_change():
    dec = SimpleNamespace(
        offsets=np.array([0, 3, 6]), is_panel=np.array([True] * 3 + [False] * 3)
    )
    a = np.array([0, 1, 1, 0, 1, 2], float)
    r = scores(a, a[::-1], dec)
    np.testing.assert_allclose(r["panels"][3:], a[3:])
    np.testing.assert_allclose(r["links"][:3], a[:3])
    np.testing.assert_allclose(r["shift"], a + bonus(a[::-1], dec.offsets))
    assert np.isclose(r["both"][5] - r["both"][4], 1)
