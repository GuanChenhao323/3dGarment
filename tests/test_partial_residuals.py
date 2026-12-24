import pytest

from experiments.structure import partial_residuals as m

A = ("A", 0)
B = ("B", 0)


def test_agreement_categories():
    rec = ("gather", A, B, 2, 100)
    assert m.category(["seam_equal", A, B], rec) == "type"
    assert m.category(["gather", B, A, 2], rec) == "donor"
    assert m.category(["gather", A, B, 2.1], rec) == "amount"
    assert m.category(["gather", A, B, 2.06 - 1e-8], rec) == "correct"


def test_reversal_and_tolerance():
    x = m.measure("gather", A, B, 2, 100, 200)
    y = m.measure("gather", A, B, 2, 200, 100)
    assert x == (150, True) and y == (0, True)
    assert m.changes(x, y)["fixed"] == 1 and not m.changes(x, y)["repair"]
    assert m.measure("seam_equal", A, B, None, 100, 103) == (3, True)
    assert m.measure("ease", A, B, 0.05, 105, 100) == (0, True)


def test_continuous_reduction():
    assert m.changes((20, False), (4, False))["persistent"] == 16
    assert m.changes((20, False), (0, True))["saved"] == 17
    assert m.changes((1, True), (4, False))["net"] == -1
    assert m.changes((1, True), (3, True))["saved"] == 0


def test_denominator_and_rejection():
    with pytest.raises(ValueError):
        m.tables([])
    r, z = m.aggregate([{"program": None, "n_gt": 3}], "program", "raw")
    assert r[0]["missing"] == 3 and r[0]["rejected"] == 1 and z.shape == (1, 2)
