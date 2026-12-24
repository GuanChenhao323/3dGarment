import pytest

from experiments.structure import grade_protection_transfer as s


def test_transfer_needs_both_groups():
    b = dict.fromkeys(s.FIELDS, 100)
    index = {
        "least_continued": {**b, "broken": 99, "directed": 101, "saved": 90},
        "connected_continued": b,
        "least_procedure": b,
    }
    rows = [
        {
            "a": "least_continued",
            "b": mode,
            "grouping": g,
            "metric": k,
            "equal_ppm": -1 if k == "broken" else 1,
            "lo_ppm": 1,
            "hi_ppm": 2,
        }
        for g in ("contour", "sewn")
        for mode in ("connected_continued", "least_procedure")
        for k in s.CLUSTER
    ]
    assert s.decision(index, rows, 0)["transfer"]
    assert not s.decision(index, rows, 1)["transfer"]
    rows[0]["equal_ppm"] = 0
    assert not s.decision(index, rows, 0)["transfer"]
    rows[-1]["lo_ppm"] = 0
    assert not s.decision(index, rows, 0)["whole_continued"]


def test_population():
    with pytest.raises(ValueError):
        s.tables([])
    with pytest.raises(ValueError):
        s.tables([{"rank": i, "result": None} for i in range(1, 501)])
