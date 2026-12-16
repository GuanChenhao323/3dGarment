import numpy as np
from fuse_and_open import motifs, transform
from grade_jacket_headers import adjacency
from stitch_topology import decoded

from sewable.core.geometry import Line
from sewable.core.pattern import Panel, Pattern, Stitch


def square(name):
    v = np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]])
    ends = [(i, (i + 1) % 4) for i in range(4)]
    return Panel(name, v, ends, [Line(v[a], v[b]) for a, b in ends])


def data():
    stitches = [Stitch(("a", 1), ("b", 3)), Stitch(("c", 1), ("d", 3))]
    for x, y in [("a", "c"), ("b", "d")]:
        stitches.extend(Stitch((x, i), (y, i)) for i in (0, 2))
    p = Pattern("x", {k: square(k) for k in "abcd"}, stitches)
    ops = [["seam_equal", list(s.a), list(s.b)] for s in stitches]
    ops[2] = ["ease", list(stitches[2].b), list(stitches[2].a), 0.1]
    return p, ops


def test_rewrite_retains_donor_and_length():
    p, ops = data()
    assert motifs(decoded(p)) == [(0, 1), (1, 0)]
    status, (q, rules, mapping) = transform(p, ops, 0, 1)
    assert status == "ok" and adjacency(decoded(q))
    assert len(mapping) == 14
    assert rules[0] == ["ease", ["c", 0], list(mapping["a", 0]), 0.1]
    assert q.panels["c"].roles[1] == "opening"
    assert "union" not in p.panels
    assert abs(q.panels["union"].area() - 20000.0) < 1e-6
    assert all(abs(q.edge((n, i)).length() - 100.0) < 1e-7 for n, i in mapping.values())


def test_refuse_non_equality_and_wrong_orientation():
    p, ops = data()
    p.stitches[0].flip = False
    assert transform(p, ops, 0, 1)[0] == "direction_or_rule"
    p.stitches[0].flip = True
    ops[0] = ["gather", *ops[0][1:3], 1.1]
    assert transform(p, ops, 0, 1)[0] == "direction_or_rule"
