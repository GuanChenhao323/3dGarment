import pytest

pytest.importorskip("torch")
from anonymous_pattern import CLOSE as C
from anonymous_pattern import END as E
from anonymous_pattern import FREE as F
from anonymous_pattern import NEXT as N
from anonymous_pattern import OPEN as O
from predict_free_runs import expand_runs, reduce_runs


def test_runs():
    s = [F, F, O, F, F, N, C, F, F, F, E]
    a, p, c = reduce_runs(s)
    assert a == [F, O, F, N, C, F, F, E] and p == [0, 2, 5] and c == [2, 2, 3]
    assert expand_runs(a, [1, 1, 1]) == a
    assert reduce_runs(expand_runs(a, [4, 3, 2]))[0] == a
    with pytest.raises(ValueError):
        expand_runs(a, [1, 2])


def test_sewn_and_free_panels():
    s = [O, O, O, N, C, C, C, N, F, F, F, F, E]
    a, p, c = reduce_runs(s)
    assert c == [4] and p == [8]
    assert expand_runs(a, [1]) == a
    a, p, c = reduce_runs([O, O, O, N, C, C, C, E])
    assert p == c == [] and expand_runs(a, []) == a
