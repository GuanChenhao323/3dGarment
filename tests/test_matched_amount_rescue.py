from experiments.structure.matched_amount_rescue import correct


def test_replace_only_failed():
    a, b = ("p", 1), ("r", 2)
    links = [{"source": "gt_match", "gt": [a, b]}]
    x = [["gather", a, b, 1.2]]
    y = [["gather", a, b, 1.4]]
    table = {(a, b): ("gather", a, 1.4, 100.0)}
    assert correct(x, x, links, table) == (y, [(0, "gather", True)])
    assert correct(x, y, links, table) == (y, [(0, "gather", False)])
    table[a, b] = ("gather", a, 1.21, 100.0)
    assert correct(x, x, links, table) == (x, [])
    assert x[0][-1] == 1.2


def test_matched_rescue_respects_failures():
    from experiments.structure.matched_amount_rescue import OUTCOMES, STAGES
    from tests.test_plan_evidence_tables import read

    saved = {(r["scope"], r["method"]): r for r in read("bound_role_scores")}
    for x in read("matched_amount_rescue"):
        y = saved[x["scope"], x["method"]]
        assert sum(x[t] for t in STAGES) == x["n"] == y["n"]
        assert x["prior"] == y["joint"] <= x["correct"] == y["full_rule"]
        assert x["incomplete"] == y["n"] - y["complete"]
        assert sum(x[t] for t in OUTCOMES) == x["eligible"]
        assert x["rescued"] <= x["passed"] <= x["eligible"] <= x["edits"]
        assert x["rescued"] + x["inherited_outside"] <= x["inherited"] <= x["eligible"]
        assert x["inherited"] <= x["inherited_edits"] <= x["edits"]
        assert x["attached"] <= x["eligible"]
        assert x["peak_um"] <= 10000
