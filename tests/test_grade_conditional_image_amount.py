import pytest

from experiments.structure.grade_conditional_image_amount import (
    ARMS,
    decide,
    error,
    verify,
)


def test_reference_error():
    assert error(1.4, 1.5, 90.0) == pytest.approx(6)
    assert error(1.6, 1.6, 240.0) == 0
    with pytest.raises(ValueError):
        error(1.2, 1.5, -1)


def test_no_fallback_leak():
    z = {
        "stitch": 1,
        "side": 0,
        "n": 7,
        "values": {**dict.fromkeys(ARMS, 1.2), "fixed": 1.1},
    }
    item = {"rules": [0, ["gather", 0, 1.2]]}
    verify([z], item)
    z["values"]["image"] = 1.3
    with pytest.raises(ValueError):
        verify([z], item)
    z["n"] = 8
    verify([z], item)
    z["side"] = 1
    with pytest.raises(ValueError):
        verify([z], item)


def test_gate():
    sums = {
        "all": {"image": 144, "original": 144},
        "separated": {**dict.fromkeys(ARMS, 2), "image": 3},
    }
    hi = {"geometry": -1, "rotated": -2}
    assert decide(hi, sums)["execute"]
    assert not decide({**hi, "geometry": 0}, sums)["signal"]
    sums["separated"]["fixed"] = 3
    assert decide(hi, sums)["signal"] and not decide(hi, sums)["execute"]
