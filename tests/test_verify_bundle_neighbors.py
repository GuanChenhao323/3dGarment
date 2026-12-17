import pytest
from verify_bundle_neighbors import validate


def test_full_budget_and_original_trace():
    a = {
        "peak_um": 10000,
        "valid": 1,
        "verified": 1,
        "self_pass": 1,
        "joint": 1,
        "full_rule": 1,
        "matched": 12,
        "hits": 12,
    }
    b = {"program": 1, "hits": 12, "matched": 12}
    validate(a, b)
    for k, v in (("peak_um", 10001), ("hits", 11), ("matched", 13), ("self_pass", 0)):
        with pytest.raises(ValueError):
            validate({**a, k: v}, b)
