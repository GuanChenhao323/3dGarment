from anonymous_pattern import CLOSE, END, FREE, OPEN
from beam_prefix import choices
from score_prefix_beam import evaluate, shape


def path(n, score):
    return {"actions": [OPEN, FREE, CLOSE] + [FREE] * n + [END], "logp": score}


def test_query_is_not_a_single_choice():
    g = path(1, -1)
    candidates = [path(0, -1), g]
    r = evaluate(
        {"one": [], "beam": candidates, "picks": choices(candidates)},
        shape(g["actions"]),
    )
    assert r["prefix"]["valid"] == r["sum"]["exact"] == 0
    assert r["mean"]["exact"] == r["any"]["exact"] == r["union"]["exact"] == 1
    assert r["counts"] == r["orders"] == 1 and r["graphs"] == 2


def test_failed_beam_retains_no_credit_from_greedy():
    g = path(1, -1)
    r = evaluate({"one": [g], "beam": [], "picks": choices([])}, shape(g["actions"]))
    assert not r["sum"]["valid"] and not r["any"]["exact"]
    assert r["prefix"]["exact"] == r["union"]["exact"] == 1
