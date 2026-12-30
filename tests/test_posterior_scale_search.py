import itertools

import numpy as np
import pytest

from experiments.structure import posterior_scale_search as fast
from experiments.structure import scale_sets as slow


@pytest.mark.parametrize("seed", range(6))
def test_exhaustive_comparison(seed):
    rng = np.random.default_rng(seed)
    for n in range(1, 7):
        w = np.log(rng.dirichlet(np.ones(4)))
        scores = [rng.uniform(1e-6, 1, (4, k % 4 + 1)) for k in range(n)]
        if n % 2 == 0:
            scores[-1][:, -1] = scores[-1][:, 0]
        pick, _ = fast.choose(w, scores)
        choice, _ = slow.choose(w, scores)
        enum = itertools.product(*(range(a.shape[1]) for a in scores))

        def value(ix, w=w, scores=scores):
            return np.exp(w) @ np.prod(
                [a[:, i] for a, i in zip(scores, ix, strict=True)], axis=0
            )

        assert pick == choice == max(enum, key=value)


def test_all_equal_and_zero():
    w = np.log(np.full(4, 0.25))
    scores = [np.zeros((4, 4)), np.ones((4, 4))]
    assert fast.choose(w, scores)[0] == (0, 0)
    assert fast.choose(w, scores[1:])[0] == (0,)
    assert fast.choose(w, [])[0] == ()


def test_committed_state_is_not_required():
    w = np.log([0.4, 0.3, 0.3])
    scores = [
        np.array([[0.91, 0.01, 0.65], [0.01, 0.91, 0.65], [0.05, 0.07, 0.65]])
    ] * 2
    assert fast.choose(w, scores)[0] == (2, 2)
