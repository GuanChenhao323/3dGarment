import torch

from experiments.structure import trace_panel_swap as t


def test_exact_exchange_only():
    a = {"p": 0, "q": 1, "r": 2}
    assert t.transposition(a, {"p": 1, "q": 0, "r": 2}) == ("p", "q")
    for x in (a, {"p": 1, "q": 2, "r": 0}, {"p": 1, "q": 3, "r": 2}, {"p": 1, "q": 0}):
        assert t.transposition(a, x) == ()
    assert {t.classify(i, j) for i in (0, 1) for j in (0, 1)} == set(t.KINDS) - {
        "rejected"
    }


def test_distance_and_tie_convention():
    target = torch.tensor([[1.0, 2.0], [4.0, 5.0]])
    r = t.contrast(target, target.flip(0), target)
    assert r["gaps"] == [3.0, -3.0] and r["prefer_win"] and r["prefer_loss"]
    tie = target * 0
    r = t.contrast(target, target, tie)
    assert r["excluded"] and not r["prefer_win"] and not r["prefer_loss"]
