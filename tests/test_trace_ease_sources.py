import pytest
from trace_ease_sources import classify
from trace_ease_sources import tests as residual_flags


def test_merged_evidence():
    m = {"ruffle_below_gather_min": 1.04, "ruffle": [2.08, 2.0]}
    assert classify(m, 0.04) == "explicit"
    assert classify({**m, "sources": ["stitch", "projection"]}, 0.06) == "projection"
    assert classify({**m, "declared_via": "program_geometry"}, 0.05) == "factor"
    assert classify({"ruffle": [1, 1.02]}, 0.02) == "other"
    with pytest.raises(ValueError):
        classify(m, 0.03)


def test_interval_contains_required():
    assert residual_flags(100, 100, 0.05) == [1, 0]
    assert residual_flags(105, 100, 0.05) == [1, 1]
    assert residual_flags(96, 100, 0.05) == [0, 0]
    assert residual_flags(97, 100, 0) == [1, 1]
    with pytest.raises(ValueError):
        residual_flags(float("nan"), 100, 0.05)
