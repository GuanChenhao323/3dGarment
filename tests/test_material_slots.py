import itertools

import numpy as np

from experiments.structure import material_slots as m


def test_exact_adaptive_and_fixed():
    rng = np.random.default_rng(10)
    active = [0, 1, 2, 5, 69, 71, 75]
    for _ in range(10):
        x = np.zeros((len(m.VALUES), 9))
        x[active[1:]] = rng.integers(0, 8, (len(active) - 1, 9))
        selected = m.optimize(x, ("adaptive", "gg", "eg"))
        for mode, y in selected.items():

            def valid(z, mode=mode):
                roles = [m.VALUES[i][0] for i in z if i]
                return (
                    mode == "adaptive"
                    or (mode == "gg" and "ease" not in roles)
                    or (mode == "eg" and len(roles) == len(set(roles)))
                )

            assert valid(y)
            score = x[y].max(0).sum()
            assert score == max(
                x[list(z)].max(0).sum()
                for z in itertools.combinations(active, 2)
                if valid(z)
            )


def test_scoring_side_and_boundary():
    x = np.array([[0, 1, 0, 30], [1, 2, 0, 30], [2, 0, 0, 0]], float)
    w = np.array([[0.7, 0.2, 0.1], [0.2, 0.6, 0.2], [0.1, 0.8, 0.1]])
    scores, sides = m.score_row(x, w, [["ease", 1, 0.1], 0], True)
    assert np.array_equal(scores[:, 0], w[:, 0]) and np.array_equal(
        scores[:, 1], w[:, 2]
    )
    assert np.all(sides[:, m.ROWS["ease"] + 2] == 1)
    assert np.all(scores[:, m.ROWS["ease"][51] + 2] == 0)
    assert np.all(np.isneginf(scores[:, m.ROWS["gather"] + 2]))


def test_grouped_binding_and_fallback():
    x = np.array([[0, 3, 1.5, 100]], float)
    offers = [[["gather", 0, 2.0], 0], [["gather", 1, 2.0], 0], [0, 0]]
    scores = {j: m.score_row(x, np.ones((3, 1)), offers[j], bool(j)) for j in range(2)}
    out = m.decode({"offers": offers, "scores": scores})
    assert set(out) == set(m.MODES)
    for name in ("adaptive", "eg", "gg", "free", "frequency", "rotation"):
        s = out[name]
        assert len(s["slots"]) == 1 and s["binding"] == [0, 0, -1]
        assert [v[1] for v in s["ops"][:2]] == [0, 1]
        assert abs(s["slots"][0][1] - 1.5) <= 0.045
    assert out["select"] == out["ordinal"]
    assert m.decode({"offers": offers, "scores": {}})["adaptive"] == out["ordinal"]
