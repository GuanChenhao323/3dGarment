import pytest
from contour_menu import ALL, measure, outcomes


def arm(clean, recovered, own):
    return measure(
        {
            "matched": 1,
            "clean": clean,
            "own_pass": own,
            "complete": 1,
            "safe": 1,
            "valid": 1,
        },
        {"match": 1, "complete": 1, "full_rule": recovered},
        1,
    )


def test_no_cross_drawing_credit():
    arms = {k: arm(1, 0, 1) for k in ALL}
    arms["strong"] = arm(0, 1, 1)
    z = outcomes(arms, 1, 1, "strong")
    assert z["choices"]["seven"]["recovered"] == 1
    assert z["choices"]["seven"]["clean"] == 1
    assert z["choices"]["seven"]["together"] == 0
    assert z["funnel"]["program"] == 1
    arms["prior"] = arm(1, 1, 0)
    assert outcomes(arms, 1, 1, "strong")["funnel"]["own"] == 1
    arms["equal"] = arm(1, 1, 1)
    x = outcomes(arms, 1, 1, "strong")
    assert x["funnel"]["success"] == 1 and x["choices"]["two"]["together"] == 0
    with pytest.raises(ValueError):
        outcomes(arms, 0, 0, "strong")
