import pytest
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN
from audit_prefix_addresses import shape
from beam_prefix import choices
from predict_panel_sequence import distinct
from score_unique_panel import intervene


def test_control():
    bank = {10: (OPEN, FREE, CLOSE)}
    v = {}
    for m, seq in (("unique", [OPEN, CLOSE, FREE, NEXT, END]), ("closed", [10, END])):
        b = distinct([(seq, -1.0)], bank)[0]
        b[0]["joint"] = b[0]["separate"] = b[0]["actions"]
        v[m] = {"one": b, "beam": b, "duplicates": 0, "picks": choices(b)}
    t = v["closed"]["one"][0]["joint"]
    r = intervene(v, t, shape(t), bank)
    assert r["detail"]["unique"]["mean"]["novel"] == 1
    assert r["detail"]["closed"]["mean"]["novel"] == 0
    assert r["closed"]["mean"]["exact"] == 1
    v["closed"] = v["unique"]
    with pytest.raises(ValueError):
        intervene(v, t, shape(t), bank)
