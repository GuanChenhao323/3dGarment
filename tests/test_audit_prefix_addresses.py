import pytest
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN
from audit_prefix_addresses import analyze, capacity, divergence
from score_anonymous_beam import shape


def test_cyclic_occupancy_keeps_gaps_and_isolated_panels():
    def ring(a, b):
        return capacity(({"x": 5, "y": 3}, [(("x", a), ("x", b), 0)]))

    assert ring(0, 1) == ring(4, 0)
    assert ring(0, 1)[0] == ring(0, 2)[0] == [0, 2]
    assert ring(0, 1)[1] != ring(0, 2)[1]
    with pytest.raises(ValueError):
        ring(0, 0)


def test_capacity_does_not_imply_correct_wiring():
    t = [OPEN, OPEN, FREE, NEXT, CLOSE, FREE, CLOSE, END]
    p = [OPEN, OPEN, FREE, NEXT, CLOSE + 1, FREE, CLOSE, END]
    r = analyze(p, t, shape(t))
    assert r["cause"] == "pointer" and r["rings"] and r["degrees"]
    assert not r["exact"]
    assert analyze(None, t, shape(t))["cause"] == "reject"


def test_first_difference_ignores_free_edges():
    assert divergence([OPEN, FREE, CLOSE, END], [FREE, OPEN, CLOSE, END]) == "same"
    assert (
        divergence([OPEN, OPEN, CLOSE, CLOSE, END], [OPEN, CLOSE, OPEN, CLOSE, END])
        == "direction"
    )
    assert (
        divergence([OPEN, FREE, CLOSE, END], [OPEN + 1, FREE, CLOSE, END]) == "opening"
    )
    assert (
        divergence(
            [OPEN, CLOSE, FREE, END], [OPEN, CLOSE, FREE, NEXT, FREE, FREE, FREE, END]
        )
        == "boundary"
    )
