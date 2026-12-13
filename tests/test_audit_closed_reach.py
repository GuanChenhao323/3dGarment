import pytest
from audit_closed_reach import blocked

from sewable.core.geometry import Line


def line(n):
    return Line([0.0, 0.0], [n, 0.0])


def test_separate_ends():
    eq = ["seam_equal", 1, 2]
    assert blocked(line(200), line(116), eq, 20)
    assert not blocked(line(200), line(117), eq, 20)
    assert blocked(line(200), line(117), eq, 10)


def test_direction():
    g = ["gather", 1, 2, 2.0]
    assert not blocked(line(200), line(100), g, 10)
    assert blocked(line(100), line(200), g, 10)
    with pytest.raises(ValueError):
        blocked(None, line(100), g, 10)
