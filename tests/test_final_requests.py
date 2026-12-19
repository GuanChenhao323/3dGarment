import numpy as np
import pytest
from final_requests import compare, details, outcome, scores


def test_partition():
    assert outcome(0, 0, True, True) == "stable"
    assert outcome(0, 0, False, False) == "swapped"
    assert outcome(0, 2, False, False) == "different"
    assert outcome(None, 0, False, False) == "new"
    with pytest.raises(ValueError):
        outcome(1, 1, True, False)


def test_missing_and_extra_penalty():
    correct = {"length": True, "correct": True, "pass": "stable"}
    target = {"X": {**correct, "pass": "different"}, "P": correct}
    rows = [
        {"counts": {"X": 2, "P": 1}, "targets": [target]},
        {"counts": {"X": 0, "P": 0}, "targets": [{"X": None, "P": None}]},
    ]
    assert scores(rows, "X", "all")["different"] == 1
    assert details(rows, "X", "final")["extra"] == 1
    assert details(rows, "X", "final")["mean_f1"] == 0.333333
    assert details(rows, "X", "tracked")["mean_f1"] == 0
    for mode, net in (("final", 0), ("tracked", -1)):
        s = compare(rows, "X", "P", mode, np.ones((2, 2)))
        assert s["net"] == net and s["common_final_net"] == net and s["f1_points"] < 0
