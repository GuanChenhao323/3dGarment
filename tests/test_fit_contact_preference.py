import numpy as np
import pytest

from experiments.structure import fit_contact_preference as f


def test_ordinal_and_stable_tie():
    def item(s):
        return {
            "score": s,
            "plan": {
                "slots": {"a": (), "b": ()},
                "stitches": [[["a", 0], ["b", 0], 0]] * s,
            },
        }

    row = {"old": 0, "items": [item(2), item(1)]}
    ids, cat = f.ranker.representatives(row)
    assert f.positive(item(1)["plan"], ids, cat) == 1
    assert f.positive(item(3)["plan"], ids, cat) == -1
    x = np.zeros((2, f.ranker.BASE + 1))
    y = x.copy()
    y[1, -1] = 1
    p = {k: {"coef": [1.0] * (f.ranker.BASE + 1)} for k in ("base", "shuffle", "local")}
    assert f.predict(row, ids, x, y, p) == {
        "old": 0,
        "base": 0,
        "local": 0,
        "shift": 1,
        "shuffle": 0,
    }
    y[1, 0] = 1
    with pytest.raises(ValueError):
        f.predict(row, ids, x, y, p)


def test_training_support():
    v = [
        {"novel": i % 2, "positive": a, "ids": b}
        for i, (a, b) in enumerate([(-1, []), (1, [2, 3]), (0, [5]), (-1, [1, 2])])
    ]
    z = f.counts(v)
    assert z[0]["n"] == 4 and z[0]["absent"] == 2 and z[0]["informative"] == 1
    assert z[2]["old_error_available"] == 1
