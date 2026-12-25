import pytest

from experiments.structure import donor_transition as m


def test_preference_despite_abstaining():
    assert m.prefer([0.9, 0.02, 0.08]) == 2
    assert m.prefer([10, 1, 1]) == 1
    with pytest.raises(ValueError):
        m.prefer([1, float("nan"), 1])


def test_flow_and_forced_direction_are_distinct():
    roles = {"oo": [0, 1, 2, 0], "cc": [2, 2, 1, 1]}
    donors = [([2, 2], [0, 0]), ([1, 2], [0, 0]), ([2, 1], [1, 0]), ([2, 1], [0, 0])]
    a = m.direction({0: 1, 1: 1, 2: 1, 3: 0}, roles, donors, range(4))
    assert a["miss_reverse"] == a["correct_reverse"] == a["reverse_correct"] == 1
    assert a["tie_o"] == 1 and a["n"] == 3
    assert a["gain"] == a["loss"] == 1 and a["original"] == a["ce"] == 1


def test_count_interaction():
    z = {"geometry": 1, "signed": 5, "amounts": 1}
    d = {"cc": z, "co": {"geometry": 6, "signed": 11, "amounts": 1}}
    t = {
        "n": 1262,
        "miss_reverse": 18,
        "reverse_miss": 4,
        "correct_reverse": 5,
        "reverse_correct": 2,
    }
    out = m.gate(t, d, [{"hi": -1}, {"hi": 0}])
    assert out["expansion"] and not out["worse"] and out["switch"]
    d["co"]["amounts"] = 0
    assert not m.gate(t, d, [{"hi": -1}])["switch"]
