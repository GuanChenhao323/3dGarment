import pytest

from experiments.structure import protection_groups as s


def test_one_group_dependence():
    rows = [
        {
            "grouping": g,
            "a": a,
            "b": b,
            "metric": k,
            "leave_min": 1,
            "leave_max": -1,
            "equal_ppm": -1 if k == "broken" else 1,
            "lo_ppm": 1,
        }
        for g in ("contour", "sewn")
        for a, b in s.PAIRS
        for k in s.FIELDS
    ]
    assert s.gates(rows) == {"transfer": 1, "whole": 1}
    rows[-len(s.FIELDS) + 1]["lo_ppm"] = 0
    assert s.gates(rows) == {"transfer": 1, "whole": 0}
    rows[4]["leave_max"] = 0
    assert s.gates(rows) == {"transfer": 0, "whole": 0}


def test_empty_predictions():
    assert not s.vector(None, s.PAIRS[0][0]).any()
    with pytest.raises(ValueError):
        s.tables([])
    v = list(range(len(s.prev.FIELDS)))
    assert list(s.vector({"procedure": {"least": v}}, "least_procedure")) == [
        s.prev.FIELDS.index(k) for k in s.FIELDS
    ]
