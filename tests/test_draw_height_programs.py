import pytest

from experiments.structure import draw_height_programs as m


def test_same_actions_keep_different_programs():
    p = {
        "actions": [1, 2],
        "mode": [0],
        "operations": [["ease", 0, 2]],
        "stitches": [[0, 1, 0]],
    }
    plans = {
        "height": p,
        "reverse": {**p, "operations": [0]},
        "mean": {**p, "actions": [3]},
        "regional": {"failure": "rejected"},
    }
    owners, groups = m.collect(plans)
    assert owners == {
        "height": "height",
        "reverse": "height",
        "mean": "mean",
        "regional": None,
    }
    assert len(groups) == 2
    r = groups["height"]["rules"]
    assert r["height_predicted"] != r["reverse_predicted"] == r["equal"]
    plans["reverse"]["stitches"] = [[0, 1, 1]]
    with pytest.raises(ValueError):
        m.collect(plans)
