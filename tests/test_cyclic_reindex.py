import numpy as np
import pytest
from audit_cyclic_reindex import anchor, reindex

from sewable.core.pattern import Line, Panel, Pattern, Stitch


def triangle(k):
    v = np.array([[3.0, 0], [1, 1], [0, 0]])
    ends = [(0, 1), (1, 2), (2, 0)]
    return Panel(k, v, ends, [Line(v[i], v[j]) for i, j in ends], roles=["a", "b", "c"])


def test_shift_address_and_inverse():
    t = Pattern(
        "t", {k: triangle(k) for k in ("x", "y")}, [Stitch(("x", 0), ("y", 2), False)]
    )
    u = reindex(t)
    assert u.stitches[0].a == ("x", 2) and u.stitches[0].b == ("y", 1)
    assert not u.stitches[0].flip
    assert u.panels["x"].roles == ["b", "c", "a"]
    assert t.panels["x"].roles == ["a", "b", "c"]
    assert reindex(reindex(u)).stitches == t.stitches
    assert np.array_equal(
        reindex(t, True).panels["x"].outline(), reindex(u, True).panels["x"].outline()
    )
    t.panels["x"].endpoints[0] = (1, 2)
    with pytest.raises(ValueError):
        reindex(t)


def test_anchor_uses_cyclic_tie_break():
    assert anchor([[1, 0], [2, 1], [1, 0], [2, 0]]) == 2
