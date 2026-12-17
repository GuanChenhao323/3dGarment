import pytest
from redraw_drafts import extract, plan, stream


def test_reverse_and_self_seams():
    obj = {
        "panels": [{"name": "q", "edges": [1] * 4}, {"name": "a", "edges": [0] * 3}],
        "stitches": [[["q", 1], ["a", 2], 1], [["q", 3], ["q", 0], 0]],
    }
    t = stream(obj)
    assert len(t) == 9 and len(plan(t)[1]) == 2
    obj["panels"].reverse()
    obj["stitches"].reverse()
    assert t == stream(obj)


def test_no_partner_replacement():
    obj = {
        "panels": [{"name": "a", "edges": [1] * 4}],
        "stitches": [[["a", 0], ["a", 1], 1], [["a", 2], ["a", 1], 0]],
    }
    with pytest.raises(ValueError):
        stream(obj)
    assert extract("{}", "geometry") == ("rejected", None)
