import pytest
from draw_structural_closure import fixed
from grade_structural_closure import overlap


def test_modal_control_does_not_reverse_donor():
    c = [0, ["gather", 1, 1.8], ["gather", 0, 2.6]]
    assert fixed(c) == [0, ["gather", 1, 1.1], ["gather", 0, 1.1]]
    assert c[-1][-1] == 2.6
    with pytest.raises(ValueError):
        fixed([["ease", 0, 0.2]])


def test_similar_totals_can_come_from_different_wins():
    rows = [
        {
            "scores": {
                "equal": {"verified": a},
                "separate": {"verified": b},
                "external": {"verified": c},
            }
        }
        for a, b, c in [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 1, 1), (1, 1, 1)]
    ]
    r = overlap(rows, "external", "verified")
    assert r["gain"] == r["learned_gain"] == 2
    assert r["common_gain"] == 1 and r["common_loss"] == 1
    assert r["learned"] == r["selected"] == 3
