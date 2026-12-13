import pytest
from anonymous_pattern import CLOSE, END, FREE, OPEN
from audit_panel_coverage import breakdown


def test_cascade():
    t = [OPEN, FREE, CLOSE, END]
    b = {"beam": [{"actions": t, "joint": t}]}
    a = {
        "any": {"valid": 1, "exact": 1, "rings": 1, "degrees": 1, "oriented": 1},
        "mean": {"exact": 0},
    }
    d = {"any": {"class_match": 1}}
    r = breakdown(b, a, d, t)
    assert r["class_exact"] == r["selection_gap"] == 1 and r["assignment_gap"] == 0
    a["any"]["rings"] = 0
    with pytest.raises(ValueError):
        breakdown(b, a, d, t)


def test_rejection():
    a = {
        "any": dict.fromkeys(("valid", "exact", "rings", "degrees", "oriented"), 0),
        "mean": {"exact": 0},
    }
    r = breakdown({"beam": []}, a, {"any": {"class_match": 0}}, [])
    assert r["rejected"] == 1 and sum(r.values()) == 1
