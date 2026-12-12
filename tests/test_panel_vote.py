import numpy as np
import pytest

pytest.importorskip("torch")
from anonymous_model import legal
from panel_vote import choose, library


def test_mask_and_support():
    state = (1, 1, 0, 2)
    logits = np.zeros(137)
    logits[4] = 0.01
    logits[9] = 15
    path = [4, 4, 4, 3, 4]

    def example(action=5, live=0, prefix=4):
        return [None, (bytes([prefix, action]), bytes([0, live]))]

    yes = [example()] * 3
    assert choose(logits, legal(state), state, path, yes) == (5, True, True)
    for bad in (example(9), example(live=1), example(prefix=5), []):
        assert choose(logits, legal(state), state, path, yes[:2] + [bad]) == (
            4,
            False,
            False,
        )


def test_reset():
    steps = np.array([[t, 0, 0, j] for j, t in enumerate([4, 4, 4, 3, 5, 4, 9, 2])])
    assert library(steps, [0, 8])[0][1] == (bytes([5, 4, 9, 2]), bytes([4, 5, 6, 7]))
