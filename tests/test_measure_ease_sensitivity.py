import pytest
from measure_ease_sensitivity import direct, empty, restrict


def test_reverse_reference():
    x = ("ease", ("b", 1), 0.04, 250)
    assert direct("p", "q", ["a", 0], ["b", 1], x) == ("q", "p")
    with pytest.raises(ValueError):
        direct("p", "q", ["a", 0], ["c", 1], x)


def test_restrict_keeps_prior_failures():
    z = {
        "t2": 1,
        "joint": 0,
        "verified": 1,
        "checks": {1: {"source": "projection", "pass": [1, 0]}},
    }
    assert restrict(z, "explicit")["verified"] == 1
    assert restrict(z, "explicit")["exposed_verified"] == 0
    assert restrict(z, "all")["verified"] == 0
    assert restrict(z, "all")["exposed_verified"] == 1
    assert not any(restrict(empty(), "all").values())
    z["checks"][1]["source"] = "explicit"
    assert restrict(z, "explicit")["verified"] == 0
    assert restrict(z, "original")["verified"] == 1
