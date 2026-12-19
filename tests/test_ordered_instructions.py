import itertools

import numpy as np
from audit_ordered_instructions import (
    annotated,
    bottleneck,
    levels,
    match,
    quality,
    rings,
)
from compare_visible_repairs import pair


def brute(a, b, fixed=False, identity=False):
    x = {u: z for c in a for u, z in c.items()}
    y = {u: z for c in b for u, z in c.items()}
    if len(x) != len(y):
        return 0
    ans = 0
    for order in itertools.permutations(y):
        m = dict(zip(x, order, strict=True))
        score = 4
        for u, v in m.items():
            sx, px, cx, ox = x[u]
            sy, py, cy, oy = y[v]
            if (
                (fixed and u[0] != v[0])
                or (identity and u != v)
                or m[sx] != sy
                or m.get(px) != py
                or cx != cy
            ):
                break
            if px:
                score = min(score, quality(ox, oy))
        else:
            ans = max(score, ans)
    return ans


def test_component_bottleneck_requires_a_perfect_matching():
    assert bottleneck(np.array([[4, 3], [4, 1]])) == 3
    assert bottleneck(np.array([[4, 0], [4, 0]])) == 0


def test_exact_and_sewn_propagation_against_exhaustive_maps():
    e = ("a", 0), ("b", 0), 1
    f = ("a", 1), ("b", 1), 0
    a = annotated(({"a": 3, "b": 2, "c": 1}, [e, f]), ops=[["gather", 0, 1.2], 0])
    for flip, side, val in ((1, 0, 1.2), (1, 0, 1.4), (1, 1, 1.2), (0, 0, 1.2)):
        u = ("a", 1), ("b", 1), flip
        v = ("a", 2), ("b", 0), 0
        t = {
            pair(*u[:2]): ("gather", u[side], val, 100),
            pair(*v[:2]): ("seam_equal", v[0], None, 50),
        }
        b = annotated(({"a": 3, "b": 2, "c": 1}, [u, v]), truth=t)
        for sewn in [False, True]:
            p, q = rings(a, sewn), rings(b, sewn)
            for fixed, identity in ((False, False), (True, False), (True, True)):
                assert match(p, q, fixed, identity) == brute(p, q, fixed, identity)
        d = levels(a, (rings(b, False), rings(b, True)))
        assert d["identity"] == 0
        assert d["fixed_exact"] == (
            0 if flip == 0 else 2 if side else 4 if val == 1.2 else 3
        )


def test_free_segments_disconnected_loops_and_donor_exchange():
    def loops(n):
        return ({"a": n, "b": 2}, [(("a", 0), ("a", 1), 0), (("b", 0), ("b", 1), 0)])

    a = annotated(loops(3), ops=[0, ["ease", 0, 1.15]])
    _, seams = loops(2)
    u, v = seams
    t = {
        pair(*u[:2]): ("ease", u[1], 1.15, 80),
        pair(*v[:2]): ("seam_equal", v[0], None, 100),
    }
    b = annotated(loops(2), truth=t)
    d = levels(a, (rings(b, False), rings(b, True)))
    assert d["exact"] == 0 and d["fixed_sewn"] == 1 and d["sewn"] == 4
    assert d["sewn"] == brute(rings(a, True), rings(b, True))


def test_receiver_threshold_and_direction():
    actual = ("gather", True, 1.2, 120)
    assert quality(("gather", True, 1.229, None), actual) == 4
    assert quality(("gather", True, 1.231, None), actual) == 3
    assert quality(("gather", False, 1.2, None), actual) == 2
    assert quality(("ease", True, 1.2, None), actual) == 1
