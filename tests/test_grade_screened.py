import pytest

pytest.importorskip("torch")
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN
from fragment_pool import entry
from grade_screened import reachable


def test_same_donor():
    a = entry(
        bytes([OPEN, FREE, FREE, NEXT] + [FREE] * 4 + [NEXT, CLOSE, FREE, FREE, END])
    )
    short = a.key[:4] + a.key[9:]
    assert reachable(short, [a], [0]) == (True, False)
    b = entry(bytes([OPEN, FREE, FREE, FREE, NEXT, CLOSE, FREE, FREE, END]))
    assert reachable(short, [a, b], [0, 1]) == (True, True)
    assert reachable(a.key, [a], [0]) == (True, True)
