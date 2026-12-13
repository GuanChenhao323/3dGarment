import pytest
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN
from audit_external_search import linear
from grade_contact_order import metrics
from predict_contact_order import pack_tree
from score_anonymous_beam import shape


def test_pruned_complete_prefix():
    t = [OPEN, FREE, FREE, NEXT, FREE, CLOSE, FREE, END]
    g = shape(t)
    r = {"tree": pack_tree(linear(t)), "beam": [], "pick": None}
    h = metrics(g, r)
    assert h["panel2"] and not h["complete2"] and not h["completed"]
    r.update(beam=[{"actions": t, "logp": -3.0}], pick=0)
    assert metrics(g, r)["exact"] == 1
    r["tree"] = []
    with pytest.raises(ValueError, match="Inconsistent"):
        metrics(g, r)
