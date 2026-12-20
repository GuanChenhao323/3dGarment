"""Verify that frozen selection is graded as one decision, including missed alternatives."""

import pytest
from grade_list_choice import ALL, CHECKS, MODES, decision, evaluate
from learn_list_choice import stats


def test_support_excludes_uninformative_lists_only_from_fit():
    result = stats([[], [0], [1], [0, 1, 1, 0], [0, 0, 0, 0]])
    assert result == {
        "n": 5,
        "full": 2,
        "mixed": 1,
        "all_pass": 1,
        "unavailable": 3,
        "no_candidate": 1,
        "rank_1": 1,
        "rank_2": 1,
        "rank_3": 1,
        "rank_4": 0,
    }


def test_missed_and_ties_are_not_graded_as_best_available():
    fail = dict.fromkeys(CHECKS, 0)
    win = dict.fromkeys(CHECKS, 1)
    old = {
        "options": [fail, win, fail, fail],
        "pick": {"joint": 0, "procedure": 1},
        "scores": {"joint": fail, "procedure": win},
    }
    pred = {m: {"pick": 0, "scores": [1, 1, 0, 0]} for m in MODES}
    x = evaluate(pred, old)
    assert x["possible"] == win
    assert x["scores"]["full"] == fail
    assert x["scores"]["procedure"] == win
    pred["full"]["pick"] = 1
    with pytest.raises(ValueError, match="Changed decision"):
        evaluate(pred, old)
    pred["full"]["scores"] = [0, 1, 0, 0]
    assert evaluate(pred, old)["scores"]["full"] == win
    old["options"][3] = {**fail, "full": 1}
    with pytest.raises(ValueError, match="Inconsistent"):
        evaluate(pred, old)


@pytest.mark.parametrize(
    ("tag", "method", "metric", "value"),
    [
        ("all", "full", "oriented", 305),
        ("all", "cost", "oriented", 306),
        ("all", "size", "oriented", 306),
        ("all", "shuffle", "oriented", 306),
        ("unseen", "full", "oriented", 2),
        ("novel", "full", "oriented", 2),
        ("all", "full", "full", 101),
        ("all", "joint", "full", 103),
    ],
)
def test_decision_requires_every_condition(tag, method, metric, value):
    scores = {
        (g, m): {"oriented": 3, "full": 0}
        for g in ("all", "unseen", "novel")
        for m in ALL
    }
    scores["all", "joint"] = {"oriented": 301, "full": 100}
    scores["all", "procedure"] = {"oriented": 306, "full": 102}
    scores["all", "full"] = {"oriented": 306, "full": 102}
    assert decision(scores) == 1
    scores[tag, method][metric] = value
    assert decision(scores) == 0
