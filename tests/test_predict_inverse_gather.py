from types import SimpleNamespace

import pytest
import torch
from predict_inverse_gather import POLICIES, decide, predict
from train_inverse_gather import GRID


def test_uses_predicted_side_and_stays_at_original_pair():
    s = [["p", 1], ["q", 2], 0]
    p = SimpleNamespace(
        edge=lambda ref: SimpleNamespace(length=lambda: {"p": 50.0, "q": 200.0}[ref[0]])
    )
    w = torch.zeros(2, 2, len(GRID))
    w[:, 0, 0] = 1
    w[:, 1, -1] = 1
    rules, trace = decide(p, [s, s], [0, ["gather", 1, 2.0]], w)
    assert [(v["index"], v["side"], v["donor_mm"]) for v in trace] == [(1, 1, 200.0)]
    for k in POLICIES:
        assert rules[k] == [0, ["gather", 1, 1.1]]
    with pytest.raises(ValueError):
        decide(p, [s], [["ease", 1, 0.02]], w[:1])


def test_rejection_has_both_decisions():
    d = {"status": "limit"}
    r = predict(None, None, None, None, None, d, None, {"independent": {"drawing": d}})
    assert r["trace"] == []
    assert r["solutions"] == {k: {"status": "generation_rejected"} for k in POLICIES}
