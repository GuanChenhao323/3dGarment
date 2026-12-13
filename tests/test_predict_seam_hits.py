import pytest
from predict_seam_hits import policy


def test_method_sources():
    old = {
        "rules": {"independent": [0]},
        "independent": {"solutions": {"independent": 1}},
    }
    new = {"rules": {"within": [1]}, "solutions": {"within": 2}}
    assert policy(old, new, "independent") == ([0], 1)
    assert policy(old, new, "within") == ([1], 2)
    with pytest.raises(ValueError):
        policy(old, new, "reference")
