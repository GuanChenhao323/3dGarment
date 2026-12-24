import numpy as np
import pytest

from experiments.structure.chord_transfer import errors, fixed
from sewable.core.pattern import Stitch


def test_fixed_witness_may_override_panel_identity():
    a, b = ("x", 0), ("y", 0)
    u, v = ("x", 2), ("y", 3)
    truth = {(u, v): ("gather", u, 1.2, 100.0)}
    table = {a: v, b: u}
    assert fixed([Stitch(a, b)], table, truth) == [["gather", b, a, 1.2]]
    with pytest.raises(ValueError):
        fixed([Stitch(a, b), Stitch(a, b)], table, truth)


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
