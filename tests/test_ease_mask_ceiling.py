import pytest
from ease_mask_ceiling import accounting, actions


def test_mask_order():
    x = ["ease", 1, 2, 0.07]
    y = ["ease", 4, 3, 0.05]
    z = ["seam_equal", 5, 6]
    assert actions([x, z, y], 2) == [x, z, ["gather", 4, 3, 1.05]]
    assert actions([x, z, y], 1) == [["gather", 1, 2, 1.07], z, y]
    with pytest.raises(ValueError):
        actions([x, z, y], 4)


def test_exhaust_or_witness():
    r = {
        "count": 2,
        "complete": 1,
        "full": 0,
        "off": ["verified"],
        "on": [],
        "log": ["amount", 0],
        "witness": {},
    }
    assert accounting(r)[0] == {"verified"}
    for change in (
        {"log": ["amount"]},
        {"log": [2, 1]},
        {"full": 1, "log": ["amount", 0]},
        {"log": ["own", 0]},
    ):
        with pytest.raises(ValueError):
            accounting({**r, **change})
    proof = {
        "gains": ["fixed_verified"],
        "scores": {"verified": 1, "fixed_verified": 1, "joint": 0, "fixed_joint": 0},
    }
    assert (
        "fixed_verified"
        in accounting({**r, "log": ["witness"], "witness": {"1": proof}})[0]
    )


def test_no_window():
    assert not accounting(
        {
            "count": 4,
            "complete": 0,
            "full": 0,
            "off": [],
            "on": [],
            "log": [],
            "witness": {},
        }
    )[0]
