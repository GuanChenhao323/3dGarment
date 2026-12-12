import numpy as np
import pytest
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN, advance
from layout_control import admissible, read_plan, slot_scores, training


def test_live_and_remaining():
    assert admissible((0, 1, 0, 0), [3]).nonzero()[0].tolist() == list(
        range(OPEN, CLOSE)
    )
    assert admissible((0, 2, 1, 0), [3]).nonzero()[0].tolist() == [CLOSE]
    assert admissible((0, 2, 0, 1), [3]).nonzero()[0].tolist() == [FREE]
    assert admissible((0, 3, 2, 0), [3, 3]).nonzero()[0].tolist() == [NEXT]
    assert admissible((1, 3, 0, 1), [3, 3]).nonzero()[0].tolist() == [END]
    with pytest.raises(ValueError):
        admissible((0, 2, 2, 0), [3])


def test_each_masked_sequence_is_completable():
    def check(state, path):
        if state is None:
            assert read_plan(path)[0] == [3, 3]
            return
        for t in np.flatnonzero(admissible(state, [3, 3])):
            if OPEN < t < CLOSE:
                continue
            check(advance(state, int(t)), [*path, int(t)])

    check((0, 0, 0, 0), [])


def test_modes_and_turns():
    a = [OPEN + 3, FREE, OPEN, NEXT, CLOSE + 1, FREE, CLOSE, END]
    b = [OPEN + 2, FREE, OPEN + 2, NEXT, CLOSE + 1, FREE, CLOSE, END]
    assert read_plan(a) == ([3, 3], ((0, 3, 1), (2, 5, 0)))
    mode, sets = training(np.array(a + b + b)[:, None], np.array([0, 8, 16, 24]))
    assert mode[(3, 3)] == read_plan(b)[1] and sets == {(3, 3)}
    row = slot_scores([(3, 0, 0), (2, 5, 0)], read_plan(a)[1])
    assert row["sewn_f1"] == row["pair_f1"] == 1 and row["flip_f1"] == 0.5
    assert slot_scores([], read_plan(a)[1])["pair_f1"] == 0
    with pytest.raises(ValueError):
        slot_scores([(0, 1, 0), (1, 2, 1)], [])
