import pytest
from audit_completed_pairs import classify


def test_side_and_unmatched():
    a, b, c, d, e, f = ([f"p{i}", 0] for i in range(6))
    stitches = [[a, b, 1], [c, d, 0], [e, f, 1]]
    codes = [["ease", 0, 0.05], ["gather", 1, 1.2], ["ease", 0, 0.1]]
    r = classify(stitches, codes, [["ease", b, a, 0.05], ["ease", c, d, 0.2]])
    assert r["ease"] == {
        "tp": 1,
        "fp": 0,
        "fn": 1,
        "directed": 0,
        "ref": 2,
        "called": 2,
        "unmatched_calls": 1,
    }
    assert r["gather"]["fp"] == 1
    with pytest.raises(ValueError):
        classify(stitches[:-1], codes, [])
