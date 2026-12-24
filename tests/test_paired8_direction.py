from types import SimpleNamespace

import pytest

from experiments.structure import paired8_direction as d
from experiments.structure.sewn_mapping import port_system


def test_cycle_not_implied_by_partners():
    def ports(order):
        return port_system(
            {"x": order, "y": [0, 1, 2]}, [(("x", i), ("y", i), 0) for i in range(3)]
        )

    src = ports([0, 1, 2])
    panels = {"x": "x", "y": "y"}
    mapping = {p: p for p in src[2]}
    assert d.flags(src, ports([1, 2, 0]), panels, mapping)["signed"]
    s = d.flags(src, ports([1, 0, 2]), panels, mapping)
    assert s["panel"] == s["flip"] == 1 and s["cycle"] == s["signed"] == 0


def test_pair_direction_and_partial():
    def stitch(i, f):
        return SimpleNamespace(a=("x", i), b=("y", i), flip=f)

    p = SimpleNamespace(stitches=[stitch(0, 0), stitch(1, 1)])
    gt = SimpleNamespace(stitches=[stitch(0, 1), stitch(1, 1)])
    links = [{"stitch": 0, "gt": [["y", 0], ["x", 0]]}, {"stitch": 1, "gt": None}]
    mapping, wrong, n = d.address(p, gt, links)
    assert n == 1 and wrong == [0] and mapping[("x", 0)] == ("y", 0)
    assert d.ppm(n, 2, 2) == 500000 and d.ppm(n - len(wrong), 2, 2) == 0
    links[1]["gt"] = links[0]["gt"]
    with pytest.raises(ValueError):
        d.address(p, gt, links)


def test_flips_and_isolated_panels():
    def ports(f):
        return port_system({"x": [0, 1], "z": [0]}, [(("x", 0), ("x", 1), f)])

    src = ports(0)
    mapping = {p: p for p in src[2]}
    s = d.flags(src, ports(1), {"x": "x", "z": "z"}, mapping)
    assert s["cycle"] == 1 and not s["signed"] and not s["flip"]
    assert not d.flags(src, src, {"x": "x"}, mapping)["signed"]
