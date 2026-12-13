from anonymous_pattern import CLOSE as C
from anonymous_pattern import END as E
from anonymous_pattern import FREE as F
from anonymous_pattern import NEXT as N
from anonymous_pattern import OPEN as A
from expose_panel_context import anchors, common


def test_ambiguity():
    assert common("abba", "aba") == {0: 0, 3: 2}
    assert common("ab", "ba") == {}
    assert common("abc", "zabc") == {0: 1, 1: 2, 2: 3}


def test_insert():
    a = [A, F, F, N, C, F, F, E]
    b = [F, F, F, F, N, *a]
    assert anchors(a, b) == [[0, 1], [1, 2]]
    assert anchors(b, a) == [[1, 0], [2, 1]]


def test_wrong_partner_and_flip():
    a = [A, A, F, N, C, C, F, E]
    b = [A, A, F, N, C + 1, C, F, E]
    assert not anchors(a, b)
    assert not anchors(a, [A + 1, *a[1:]])
