"""Exercise loop, multiplicity, orientation and distinct free run semantics."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip("torch")
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN
from check_slot_incidence import trace, verify


def test_rings():
    t = trace([OPEN, OPEN + 1, FREE, NEXT, CLOSE, CLOSE, FREE, END])
    assert all(verify(t, t).values())
    a = trace([OPEN, OPEN + 1, FREE, FREE, NEXT, CLOSE, CLOSE, FREE, END])
    assert list(verify(a, t).values()) == [1, 1, 1, 1, 0]
    b = trace([OPEN, OPEN, FREE, NEXT, CLOSE, CLOSE, FREE, END])
    assert list(verify(b, t).values()) == [1, 1, 0, 0, 0]
    c = trace([OPEN, CLOSE, FREE, NEXT, OPEN + 1, CLOSE, FREE, END])
    assert not any(verify(c, t).values())
    with pytest.raises(ValueError):
        trace([OPEN, CLOSE + 1, FREE, END])


def test_cyclic_rotation_and_isolated_panels():
    t = trace([OPEN, FREE, CLOSE, NEXT, FREE, FREE, FREE, END])
    u = trace([FREE, FREE, FREE, NEXT, FREE, OPEN, CLOSE, END])
    assert all(verify(t, u).values())
    short = trace([OPEN, FREE, CLOSE, END])
    assert verify(t, short)["incidence"] == 0
