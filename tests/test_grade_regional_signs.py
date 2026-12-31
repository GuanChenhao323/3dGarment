from experiments.structure import grade_regional_signs as g


def test_mixed_witness():
    a, b, c, d = [
        {"picks": v, "actions": [1]} for v in ([1, 1], [2, 2], [1, 2], [1, 3])
    ]
    grades = [dict.fromkeys(g.METRICS, 0) for _ in range(4)]
    grades[3].update(incidence=1, full=1)
    grades[2]["incidence"] = 1
    v = g.analyze([a, b, c, d], 2, grades)
    assert v["any_outside"] == v["changed"] == v["mixed_choice"] == 1
    assert v["new_choice"] == 0
    assert v["incidence_gain"] == 1 and v["incidence_requires"] == 0
    assert v["full_gain"] == v["full_requires"] == 1
    s = g.analyze([a, b, {"failure": "address"}, d], 3, grades)
    assert s["new_choice"] == s["address"] == s["available"] == 1


def test_gate():
    c = {
        ("novel", g.PRIMARY): {"incidence": 11, "exact": 6},
        ("novel", "random_resolve"): {"incidence": 9},
        ("all", g.PRIMARY): {"full": 131},
        ("all", "whole"): {"full": 131},
    }
    t = {
        ("novel", g.PRIMARY): {"incidence": 8},
        ("all", g.PRIMARY): {"full": 125, "oriented": 320, "failed": 0},
    }
    assert g.gate(c, t) == {"draw": 1, "train": 1}
    c["novel", "random_resolve"]["incidence"] += 1
    t["all", g.PRIMARY]["failed"] += 1
    assert g.gate(c, t) == {"draw": 0, "train": 0}
