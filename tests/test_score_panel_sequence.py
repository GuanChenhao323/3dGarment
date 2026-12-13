import pytest
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN
from audit_prefix_addresses import shape
from beam_prefix import choices
from predict_panel_sequence import distinct
from score_panel_sequence import metrics

BANK = {10: (OPEN, FREE, CLOSE)}


def item():
    out = {}
    for m, tok in (("mixed", [10, END]), ("edge", [OPEN, FREE, CLOSE, NEXT, END])):
        p = distinct([(tok, -2.0)], BANK)[0][0]
        p["joint"] = p["separate"] = p["actions"]
        out[m] = {"one": [], "beam": [p], "picks": choices([p]), "duplicates": 0}
    return out


def test_metrics():
    v = item()
    t = v["edge"]["beam"][0]["actions"]
    a = metrics(v, t, shape(t), BANK)
    assert a["edge"]["mean"]["exact"] == a["mixed"]["mean"]["exact"] == 1
    assert a["edge"]["greedy"]["valid"] == 0
    assert a["detail"]["mixed"]["mean"]["literal"] == 0
    assert a["detail"]["edge"]["mean"]["literal"] == 1
    v["edge"]["beam"][0]["panels"] = 0
    with pytest.raises(ValueError):
        metrics(v, t, shape(t), BANK)


def test_wrong_assign():
    v = item()
    t = v["edge"]["beam"][0]["actions"]
    v["mixed"]["beam"][0]["joint"] = [OPEN, CLOSE, FREE, END]
    with pytest.raises(ValueError):
        metrics(v, t, shape(t), BANK)
