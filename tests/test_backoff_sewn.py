import pytest

from experiments.structure.backoff_sewn import choice, passes


def test_all_changed_commands_need_specific_keys():
    assert choice([0, 1], [0, 2], ["word", "sized"])["use"] == "ordinal"
    assert choice([1, 1], [0, 2], ["word", "sized"])["use"] == "named"
    assert choice([0], [0], ["sized"])["use"] == "named"
    assert choice([], [], [])["use"] == "named"
    with pytest.raises(ValueError):
        choice([0], [1], [])


def test_net_seam_harm_stops_transfer():
    d = {
        "joint": 3,
        "verified": 0,
        "t2": 0,
        "harm": 0,
        "t1_fail": 0,
        "iou_ppm": 0,
        "f1_ppm": 0,
    }
    assert passes(d, 500)
    assert not passes({**d, "harm": 1}, 500)
