import pytest
from project_context_kernel import requests
from summarize_context_kernel import gate


def test_no_overlapping_cached_names():
    base = {"rules": {"typed": [0]}, "solutions": {"typed": {}}}
    other = {"rules": {"frequency": [0]}, "solutions": {"frequency": {}}}
    b = {"rules": {"plan": [1], "typed": [0], "frequency": [2]}}
    chosen, cache = requests(b, base, other)
    assert chosen["position"] == [0] and chosen["frequency"] == [2]
    assert cache["rules"]["frequency"] == [0]
    conflict = {field: {**other[field], **base[field]} for field in other}
    with pytest.raises(ValueError, match="Conflicting caches"):
        requests(b, base, conflict)


def test_two_distinct_controls():
    main = {
        "method": "plan",
        "t1_fail": 10,
        "verified": 15,
        "iou_sum": 100000000,
        "f1_sum": 150000000,
    }
    controls = {"typed": main, "position": main}
    pairs = [
        {"method": "plan", "control": a, "metric": "joint", "lo_ppm": 10, "group_lo": 1}
        for a in controls
    ]
    assert gate(main, controls, pairs)["adopt"] == 1
    with pytest.raises(ValueError):
        gate(main, controls, pairs[:1])
    assert gate({**main, "iou_sum": 98999999}, controls, pairs)["adopt"] == 0
    pairs[1]["group_lo"] = 0
    assert gate(main, controls, pairs)["adopt"] == 0
