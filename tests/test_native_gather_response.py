"""Topology exclusions and sensitivity checks on synthetic responses."""

import pytest

pytest.importorskip("pygarment")
from experiments.structure import native_gather_response as response


def seams():
    return [{"bundle": k, "call": 5, "params": []} for k in range(4)]


def test_one_vs_independent():
    x = [15, 20, -12, -15]
    runs = {"cuff.top_ruffle": {"status": "ok", "columns": [x, x]}}
    t, s = response.stats(seams(), runs)
    assert t["respond"] == t["ruffle"] == t["found_unnamed"] == 4
    assert (
        t["multiple"]
        == t["complete"]
        == t["compressed"]
        == t["large3"]
        == t["small3"]
        == 1
    )
    assert s["small"] == s["large"]
    runs["waistband.waist"] = {"status": "ok", "columns": [[-15, -20, -12, -15]] * 2}
    t, _ = response.stats(seams(), runs)
    assert t["large3"] == t["small3"] == 2
    assert t["multiple"] == 2


def test_missing_is_not_compression():
    for runs in (
        {},
        {"x": {"status": "role"}},
        {"a": {"status": "ok", "columns": [[0, 10, 10, 30], [0, 10, 10, 30]]}},
    ):
        t, _ = response.stats(seams(), runs)
        assert not t["complete"] and not t["compressed"] and not t["ruffle"]


def test_control_ranges():
    d = {
        "cuff": {"top_ruffle": {"type": "float", "range": [1, 3], "v": 1.1}},
        "pants": {"rise": {"type": "float", "range": [0, 1], "v": 0.9}},
        "left": {"width": {"type": "int", "range": [1, 3], "v": 2}},
        "collar": {"type": "float", "range": [0, 1], "v": 0.5},
    }
    assert dict(response.controls(d, {"left.width"})) == {
        ("cuff", "top_ruffle"): 2,
        ("pants", "rise"): -1,
        ("left", "width"): 0,
    }
