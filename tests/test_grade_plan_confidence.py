from experiments.structure.grade_plan_confidence import gate, measure, sign


def test_exact():
    assert sign(0, 0) == sign(3, 3) == 1
    assert sign(6, 0) == sign(0, 6) == 0.03125
    assert sign(7, 1) == 18 / 256
    assert all(
        gate({"high_only": 16, "low_only": 4}, {"high_only": 2, "low_only": 1}).values()
    )


def test_order_restriction():
    a = {"both": 1, "order": 1, "size": [2, 1, 0], "key": "a"}
    b = {**a, "both": 0}
    c = {**b, "order": 0}
    d = measure("size", "given_order", [(a, c), (b, a), (a, a)])
    assert d["pairs"] == 2 and (d["high_only"], d["low_only"]) == (0, 1)
    assert d["sizes"] == d["orders"] == 1
