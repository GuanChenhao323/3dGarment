from copy import deepcopy

from experiments.structure import audit_edit_margin as audit
from experiments.structure import grade_edit_margin as grade


def fixture():
    scores = {}
    for k, hits in (("sum", 10), ("margin", 12)):
        scores["novel", k + "_list"] = {
            "n": 42,
            "incidence": hits,
            "stitches": hits + 1,
        }
        scores["novel", k] = {"incidence": 10, "oriented": 6}
        scores["all", k] = {"oriented": 318, "failed": 0}
    scores["all", "sum_list"] = {"oriented": 350}
    scores["all", "margin_list"] = {"oriented": 345}
    return scores, {("novel", "margin_list"): {"oriented": 1}}


def test_list_and_selected_outputs_have_different_decisions():
    t, v = fixture()
    a, b = grade.decision(t, v)
    assert (a["draw"], b["draw"], a["selection"], b["selection"]) == (1, 1, 0, 1)
    assert (b["no_count"], b["no_graph"], b["missed"]) == (29, 1, 2)
    for key, field, value in [
        (("novel", "margin_list"), "incidence", 11),
        (("all", "margin_list"), "oriented", 344),
    ]:
        q = deepcopy(t)
        q[key][field] = value
        r = grade.decision(q, v)[1]
        assert r["selection"] == 0 and r["draw"] == 1
    for group, field, value in [
        ("all", "failed", 1),
        ("all", "oriented", 317),
        ("novel", "incidence", 9),
        ("novel", "oriented", 5),
    ]:
        q = deepcopy(t)
        q[group, "margin"][field] = value
        r = grade.decision(q, v)[1]
        assert r["selection"] == 1 and r["draw"] == 0
    v["novel", "margin_list"]["oriented"] = 0
    assert grade.decision(t, v)[1]["selection"] == 0


def test_loss_accounting_uses_first_success_on_each_metric(monkeypatch):
    monkeypatch.setattr(
        audit,
        "validate",
        lambda plans: {"sum": ["anchor"], "margin": ["anchor", "fixed", "changed"]},
    )
    miss = {"incidence": 0, "oriented": 0, "stitches": 1}
    graph = dict(miss, incidence=1)
    order = dict(graph, oriented=1)
    ref = {
        "input": {grade.gen.STUDY: "abc"},
        "novel": 1,
        "unseen": 1,
        "missing": 0,
        "outputs": {"sum_list": miss, "margin_list": order},
        "scores": {"sum": [miss], "margin": [miss, graph, order]},
    }
    a = audit.examine([{"plans": {}}, ref], {grade.gen.STUDY: "abc"})["result"]
    assert not a["sum"]
    assert a["margin"] == {
        "fixed": 1,
        "changed": 1,
        "incidence_fixed": 1,
        "incidence_total_available": 1,
        "oriented_changed": 1,
        "oriented_total_available": 1,
    }
