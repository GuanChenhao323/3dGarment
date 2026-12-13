import numpy as np
import pytest
from grade_image_amount import NAMES, errors, exchange


def test_scopes():
    items = [(0, 0.5, 100, "other"), (1, 0.9, 10, "modal")]
    np.testing.assert_allclose(errors(items, [0.54, 0.9], "other"), [0, 4])
    np.testing.assert_allclose(errors(items, [0.54, 0.9], "modal"), [1, 0])
    with pytest.raises(ValueError):
        errors(items, [float("nan"), 0.9], "other")


def fake(i):
    donors = {
        str(j): {m: [i / 3 if m == "single" else j / 3] for m in NAMES} for j in (1, 2)
    }
    return {
        "donors": donors,
        "items": [(0, i / 3, 60, "other")],
        "shifted": donors[str(3 - i)],
        "local": {m: {"eligible": 1, "within": 1, "error_um": 0} for m in NAMES},
    }


def test_conditional_control():
    r = [fake(1), fake(2)]
    result = exchange(r, 2)
    assert [x["hits"] for x in result["controls.csv"]] == [2, 2, 2, 0, 2, 0]
    assert [x["expected_milli"] for x in result["exchange.csv"]] == [2000, 1000, 1000]
    assert [x["expected_um"] for x in result["exchange.csv"]] == [0, 10000, 10000]
    with pytest.raises(ValueError):
        exchange(r[:1], 1)


def test_eligibility():
    r = [fake(1), fake(2)]
    r[0]["local"]["single"]["eligible"] = 2
    with pytest.raises(ValueError):
        exchange(r, 2)
