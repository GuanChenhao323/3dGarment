from itertools import product

import pytest

from experiments.structure import grade_supervision as m


def test_decomposition():
    for a, b, c, d in product((0, 1), repeat=4):
        r = m.differences(
            {
                "direct": {"raw": {"t2": a}},
                "height": {"raw": {"t2": b}, "mode": {"t2": c}, "predicted": {"t2": d}},
            }
        )
        assert r["total"] == d - a == r["layout"] + r["lookup"] + r["reader"]


def test_reuse_requires_geometry_rules_and_solution():
    item = {
        "drawing": {"status": "ok", "geometry": {"stitches": [0]}},
        "solutions": {"equal": 2, "height_predicted": 3, "height_mode": 4},
        "rules": {"equal": [0], "height_predicted": [1], "height_mode": [2]},
    }
    scores = {"height": {k: {"oriented": 1, "result": k} for k in m.prior.POLICIES}}
    prev = {
        "owners": {k: "height" if k == "height" else None for k in m.draw.prior.ARMS},
        "entries": {"height": item},
    }
    a = {
        "previous": "height",
        "drawing": item["drawing"],
        "solutions": {"equal": 2, "direct_predicted": 4, "direct_mode": 4},
        "rules": {"equal": [0], "direct_predicted": [2], "direct_mode": [2]},
    }

    def attempt():
        return m.reuse(
            a,
            ["direct"],
            {"direct": {"stitches": [0]}},
            {"direct": {"oriented": 1}},
            prev,
            scores,
        )

    assert attempt()[0]["direct"]["predicted"]["result"] == "mode"
    a["solutions"]["direct_predicted"] = 2
    assert attempt() is None
    a["drawing"] = {"status": "ok", "geometry": {"stitches": [1]}}
    with pytest.raises(ValueError):
        attempt()


def test_strict_joint_threshold():
    t = {
        ("all", a, k): {
            "n": 500,
            "joint": 9,
            "t1_fail": 2,
            "verified": 12,
            "iou_sum": 300000000,
            "f1_sum": 300000000,
        }
        for a in m.ARMS
        for k in m.POLICIES[a]
    }
    t["all", "height", "predicted"]["joint"] = 10
    pairs = [
        {"group": "all", "arm": a, "policy": "mode", "metric": "joint", "lo": 1}
        for a in ("direct", "marginal")
    ]
    assert m.decision(t, pairs)["benefit"] == 1
    pairs[1]["lo"] = 0
    assert m.decision(t, pairs)["benefit"] == 0
