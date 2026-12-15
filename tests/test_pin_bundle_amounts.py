import math

import pytest
from pin_bundle_amounts import choices


def test_direction_and_majority():
    for side in (0, 1):
        for donor in (0, 1):
            cmd = ["ease", donor, 0.01]
            a, b = math.log1p(0.04), math.log1p(0.08)
            v, reason = choices(cmd, side, [a, b], [b, b], {False: a})
            assert reason == "mixed" and v["majority"] == cmd and v["unanimous"] == cmd
            v, reason = choices(cmd, side, [a], [b, b, a], {False: a})
            assert reason == "majority" and v["majority"] == [
                "ease",
                donor,
                pytest.approx(0.08),
            ]
            assert v["unanimous"] == cmd
            assert all(c[:2] == cmd[:2] for c in v.values())


def test_no_label_and_repeated_gather():
    cmd = ["gather", 1, 1.23]
    a = math.log(1.6)
    v, reason = choices(cmd, 1, [], [a], {True: a})
    assert reason == "sparse" and v["majority"] == v["median"] == cmd
    v, reason = choices(cmd, 1, [a, a], [], {True: a})
    assert reason == "unanimous"
    assert v["unanimous"] == v["majority"] == ["gather", 1, pytest.approx(1.6)]
    assert set(choices(0, 0, [], [], {})[0].values()) == {0}
