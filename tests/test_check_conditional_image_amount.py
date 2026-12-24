import pytest

from experiments.structure.check_conditional_image_amount import errors, summary


def test_receiver_units():
    assert errors({"g": 1.2}, 1.5, 60.0)["g"] == pytest.approx(12.0)
    assert errors({"g": 1.5}, 1.5, 60.0)["g"] == 0


def test_unsupported_and_crossing():
    d = {"image": 2.0, "rotated": 1.0}
    z = {"image": 3.0, "geometry": 5.0, "rotated": 6.0}
    n = {"image": 3.0, "geometry": 3.0, "rotated": 3.0}
    rows = summary([(64, z, d), (0, n, dict.fromkeys(d, 0.0))])
    assert len(rows) == 6
    assert rows[0]["gained"] == 1 and rows[0]["n"] == 2
    assert rows[3]["worse"] == 1
    assert rows[4]["n"] == 1 and float(rows[4]["move_sum_mm"]) == 0.0
