import pytest
from compare_visible_repairs import pair

from experiments.structure.grade_verified_edits import READERS, recover, summary


def test_reverse_map_and_amount_boundary():
    a, b, c, d = ("s", 0), ("p", 1), ("r", 0), ("d", 0)
    truth = {pair(c, d): ("ease", d, 0.1, 110)}
    link = {"gt": [c, d], "type": "ease", "source": "gt_match", "stitch": 0}

    def read(cmd):
        return recover(truth, [[a, b]], [link], [cmd])[pair(a, b)]

    assert read(["ease", b, a, 0.13]) == (["ease", b, a, 0.1], "correct")
    assert read(["ease", b, a, 0.131])[1] == "amount"
    assert read(["ease", a, b, 0.1])[1] == "side"
    assert read(["seam_equal", a, b])[1] == "type"
    link["source"] = "pred"
    with pytest.raises(ValueError):
        read(["ease", b, a, 0.1])


def test_paired_results_design_weights():
    def trial(win):
        return {
            k: {
                "success": int((k == "ratio") == win),
                "target": 1,
                "harm": 0,
                "broken": 0,
                "cut": 0,
                "blocked": 0,
                "limited": 0,
            }
            for k in READERS
        }

    row = summary([[trial(True)] * 8, [trial(False)] * 4], "soft", "all")[2]
    assert row["reader"] == "ratio" and row["mean_ppm"] == 500000
    assert row["delta_ppm"] == 0 and row["lo"] == "na"
    assert (row["gains"], row["losses"]) == (8, 4)
