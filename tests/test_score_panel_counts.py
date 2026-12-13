import pytest
from anonymous_pattern import CLOSE, END, FREE, OPEN
from score_anonymous_beam import shape
from score_panel_counts import score
from train_panel_counts import extract


def test_keep_failures_and_separate_free_counts():
    a = [OPEN, CLOSE, FREE, END]
    b = [OPEN, CLOSE, FREE, FREE, END]
    r = score(a, shape(a), {"actions": b, "plan": extract(b)})
    assert r["oriented"] and r["ordered"] and not r["plan"] and not r["rings"]
    f = score(a, shape(a), {"actions": None, "plan": None})
    assert not (f["valid"] or f["ordered"] or f["plan"])
    with pytest.raises(ValueError):
        score(a, shape(a), {"actions": b, "plan": extract(a)})
