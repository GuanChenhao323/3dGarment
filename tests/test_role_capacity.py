"""Check paired bounds, directional classification and structural partitions."""

import numpy as np
import pytest
from role_capacity import differences, group, simultaneous, split

from sewable.core.geometry import Line
from sewable.core.pattern import Panel, Pattern, Stitch


def test_joint_radius():
    parts = {}
    for name, w in (("a", 120.0), ("b", 100.0)):
        v = np.array([[0.0, 0.0], [w, 0.0], [w, 50.0], [0.0, 50.0]])
        ends = [(i, (i + 1) % 4) for i in range(4)]
        parts[name] = Panel(name, v, ends, [Line(v[i], v[j]) for i, j in ends])
    a, b = ("a", 0), ("b", 0)
    p = Pattern("test", parts, [Stitch(a, b)])
    ref = [["gather", a, b, 1.2]]
    x = simultaneous(p, ref, ref)
    assert x["fits"] and x["peak_mm"] == pytest.approx(0.0)
    assert not simultaneous(p, ref, [["seam_equal", a, b]])["fits"]
    with pytest.raises(ValueError):
        simultaneous(p, ref, [["gather", b, ("a", 1), 1.2]])


def test_donor_and_amount():
    a, b = ("a", 0), ("b", 0)
    labels = {(a, b): ("gather", b, 1.2, 120.0)}
    trace = [{"stitch": 0, "source": "gt_match", "gt": (b, a), "type": "gather"}]

    def errors(op):
        return differences([(a, b, 0)], trace, [op], labels)

    assert not errors(["gather", a, b, 1.22])
    assert errors(["gather", a, b, 1.25])[0][1] == "amount"
    assert errors(["gather", b, a, 1.2])[0][1] == "donor"
    assert errors(["seam_equal", a, b])[0][1] == "type"


def test_capacity_partition():
    assert group({"incidence": 1, "oriented": 0, "exact": 0}) == "graph_only"
    with pytest.raises(ValueError):
        group({"incidence": 0, "oriented": 1, "exact": 1})
    z = {"full": 1, "fits": 0, "joint": 0}
    row = {"complete": 1, "bound": {"feasible": 1}, "results": {"x": z}}
    assert split(row, "x") == "conflict"
    z["fits"] = 1
    assert split(row, "x") == "remaining"
    row["bound"]["feasible"] = 0
    assert split(row, "x") == "blocked"
