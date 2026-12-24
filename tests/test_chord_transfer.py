import numpy as np
import pytest

from experiments.structure.chord_transfer import errors
from sewable.core.geometry import Line
from sewable.core.pattern import Panel, Pattern


def panel(v):
    ep = [(i, (i + 1) % len(v)) for i in range(len(v))]
    return Pattern("p", {"a": Panel("a", v, ep, [Line(v[i], v[j]) for i, j in ep])}, [])


def test_fixed_addresses_ignore_only_translation():
    v = np.array([[0.0, 0.0], [30.0, 0.0], [30.0, 90.0], [0.0, 90.0]])
    a, b = panel(v), panel(v + 73)
    same = {("a", i): ("a", i) for i in range(4)}
    rot = {("a", i): ("a", (i + 2) % 4) for i in range(4)}
    x = errors(a, b, same)
    assert max(x.values()) < 1e-10
    y = errors(a, b, rot)
    assert y["chord"] == pytest.approx(120.0) and y["axial"] > 1.0
    assert y["cross"] < 1e-10 and y["frame"] == pytest.approx(0.5 * y["axial"])
