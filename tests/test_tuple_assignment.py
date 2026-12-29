"""Adversarial tests for order, direction, loops and shared 3 mm thresholds."""

from experiments.structure import tuple_allocation as alloc
from experiments.structure import tuple_reach as reach
from experiments.structure import tuple_signed as signed


def test_roles_do_not_imply_numeric_or_executable():
    a, b = ("a", 0), ("b", 0)
    s = (a, b)
    truth = {s: ("gather", a, 1.5, 100.0)}
    good = {s: ["gather", a, b, 1.5]}
    far = {s: ["gather", a, b, 1.8]}
    lengths = [{a: 150.0, b: 100.0}, None]
    assert reach.bits(s, s, truth, [good, far], lengths) == 7
    assert reach.bits(s, s, truth, [far, good], lengths) == 9
    assert reach.bits(s, s[::-1], truth, [good, good], lengths) == 0
    assert reach.bits(s, s, truth, [good, good], [None, None]) == 11


def test_panel_assignment_preserves_loops():
    src = [(("a", 0), ("b", 0)), (("a", 1), ("a", 2))]
    dst = [(("x", 0), ("x", 1)), (("y", 0), ("x", 2))]
    assert reach.compatible(src, dst, {"a": "x", "b": "y"})
    assert not reach.compatible(src, dst, {"a": "y", "b": "x"})
    assert not reach.compatible(src, dst, {"a": "x"})


def test_transfer_recovers_side_without_geometry_and_ignores_gaps():
    a, b, c = ("a", 1), ("a", 4), ("a", 5)
    d = ("b", 0)
    p, q, r, s = ("x", 0), ("x", 1), ("x", 2), ("y", 0)
    data = ({"a": 6, "b": 1, "z": 3}, [(a, d, 0), (c, b, 1)])
    target = ({"x": 3, "y": 1, "w": 7}, [(s, p, 0), (q, r, 1)])
    truth = {(p, s): ("gather", s, 1.6, 30.0), (q, r): ("ease", q, 0.08, 60.0)}
    codes, m = alloc.transfer(data, target, truth)
    assert codes == [["gather", 1, 1.6], ["ease", 1, 0.08]]
    assert dict(m)[("z", -1)] == ("w", -1)
    first = signed.rings(signed.annotated(data, ops=codes), True)
    ref = signed.rings(signed.annotated(target, truth=truth), True)
    ranges = {v: {t: (80.0, 80.0) for t in signed.RADII} for v in (a, b, c, d)}
    result = signed.match(first, first, ref, ranges)
    assert not result["full"]["bad"]
    assert result["r10"]["bad"] == [a]
    assert result["joint_edit"]["bad"] == [a]
