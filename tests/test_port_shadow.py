import numpy as np
import pytest

from experiments.structure import port_shadow as s


def test_holdout_statistics_are_not_shared():
    x = np.arange(24, dtype=float).reshape(8, 3)
    y = x.copy()
    y[6:] *= -100
    assert np.array_equal(s.normalize(x, 6)[:6], s.normalize(y, 6)[:6])
    assert not np.array_equal(s.normalize(x, 6)[6:], s.normalize(y, 6)[6:])
    with pytest.raises(ValueError):
        s.normalize(x, 8)


def test_named_first_plateau_and_isolates():
    opts = [
        ("a", ((0, "b", 1, 0, 0),)),
        ("b", ((0, "a", 1, 0, 0),)),
        ("c", ((0, "", 0, 0, 0),)),
    ]
    x = np.array([[1.0, 1.0, -0.5], [1.0, 1.0, 0.5]])
    fs = [
        s.profiles.feature(p, s.profiles.cert.menus.signature(v), "named")
        for p, v in opts
    ]
    bank = {("a", "b", 1, 0): (0, {0: 0})}
    got = s.lists(opts, x, bank, s.search.factorize(opts), fs)
    assert [len(r["plans"]) for r in got] == [2, 2]
    assert [len(r["plans"][0]["slots"]) for r in got] == [2, 3]
    assert [r["plans"] for r in got] == [
        r["named"]["plans"] for r in s.profiles.predict(opts, x, bank, True, None)
    ]
