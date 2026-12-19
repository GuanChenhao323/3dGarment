from audit_contour_support import obtainable, proposals
from fit_contour_amounts import Pool


def test_coverage_and_reweighting():
    p = Pool(
        [(1.1, 110, 100)] * 5 + [(1.12, 112, 100), (1.5, 150, 100), (2.0, 200, 100)],
        "gather",
    )
    assert proposals(p, 200, 100, False) == [1.1, 1.5, 2.0]
    assert proposals(p, 200, 100, True) == [2.0, 1.5, 1.1]
    assert len(proposals(p, 1000000, 50, True)) == 3


def test_amount_direction():
    assert obtainable(1.125, ["gather", None, 1.1, 100])
    assert not obtainable(1.125, ["gather", None, 1.1, 200])
    assert obtainable(0.031, ["ease", None, 0.01, 100])
