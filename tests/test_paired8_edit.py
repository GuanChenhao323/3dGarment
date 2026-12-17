from types import SimpleNamespace

import pytest
from paired8_assembly import summarize
from paired8_edit import requests, updated
from paired8_precision import stats


def test_fixed_side_and_separate_reference_amount():
    edges = {("a", 1): 153.0, ("b", 2): 100.0}
    p = SimpleNamespace(edge=lambda key: SimpleNamespace(length=lambda: edges[key]))
    same = ["seam_equal", ["a", 0], ["b", 0]]
    label = ["gather", ["a", 1], ["b", 2]]
    parent = [same, [*label, 1.51]]
    t = [same, [*label, 1.5]]
    j, controls = requests(p, parent)
    assert j == 1 and controls["parent"] == controls["repeat"] == parent
    assert controls["measured"][1][3] == pytest.approx(1.53 * 1.05)
    assert controls["emitted"][1][3] == pytest.approx(1.51 * 1.05)
    changed = updated(parent, t, j)
    assert changed[0] == same and changed[1][3] == pytest.approx(1.5 * 1.05)
    assert parent[1][3] == 1.51 and t[1][3] == 1.5
    with pytest.raises(ValueError):
        updated(parent, [same, ["gather", ["b", 2], ["a", 1], 1.51]], j)


def test_status_and_strict_precision():
    assert stats([3, 3.0000001, 3.000005]) == {
        "bad": 2,
        "sensitive": 1,
        "peak_nm": 3000005,
    }
    with pytest.raises(ValueError):
        stats([float("nan")])
    row = summarize("parent", None)
    assert row["ran"] == 0 and row["frames"] == row["converged"] == -1
