import pytest
from evaluate_replay_contexts import reuse, roles


def test_anchor_choice_ignores_continuous_prediction_but_checks_direction():
    a = ["gather", 0, 1.2]
    b = ["gather", 0, 1.5]
    c = ["gather", 1, 1.2]
    assert reuse([0, a], [["ease", 0, 0.02], b]) == "median_count"
    assert reuse([a], [c]) == "new"
    assert reuse([a], [0]) == "equal_count"
    with pytest.raises(ValueError):
        reuse([a], [0, a])


def test_unmatched_gather_is_not_a_false_positive(monkeypatch):
    import evaluate_replay_contexts as module

    ops = [["gather", ("a", i), ("b", i), 1.4] for i in range(3)]
    monkeypatch.setattr(module, "expand", lambda obj, codes: ops)
    truth = [ops[0], ["ease", ("b", 1), ("a", 1), 0.03]]
    v = roles({}, [], truth)
    assert v["false_gather"] == v["correct"] == v["false_ease"] == v["unmatched"] == 1
