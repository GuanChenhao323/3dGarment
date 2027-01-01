import numpy as np

from experiments.structure.layout_reader import multipliers, similarity


def test_presence_jaccard_and_stable_neighbors():
    x = np.array([[1, 0, 0], [1, 0, 1], [1, 1, 1], [0, 1, 1]], bool)
    sim = similarity(x, x.sum(1), [0, 2])
    assert np.allclose(sim, [0.5, 1.0, 2 / 3, 1 / 3])
    ids = np.arange(40)
    label = (ids >= 32).astype(int)
    group = (ids, label, np.array([0.8, 0.2]))
    weights = multipliers(group, np.zeros(40))
    assert np.allclose(weights**2, [(32 + 6.4) / 32, 1.6 / 8])
    assert np.allclose(
        multipliers((ids[:4], np.array([0, 1, 1, 1]), np.array([0.25, 0.75])), sim), 1.0
    )
