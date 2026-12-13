import torch
from anonymous_pattern import CLOSE, END, FREE, OPEN
from predict_joint_assignment import infer, select
from train_joint_assignment import MODES, Assignment, strip


def test_erasure_prevents_copying():
    x = torch.zeros(3, 2)
    nets = {k: Assignment(2).eval() for k in MODES}
    a = [OPEN, OPEN, CLOSE, CLOSE, END]
    b = [OPEN + 3, OPEN + 1, CLOSE + 1, CLOSE, END]
    rows = infer(nets, x, [a, None, b])
    assert rows[0] == rows[2]
    for k in MODES:
        assert rows[1][k] is None
        assert strip(rows[0][k]) == strip(a)


def test_no_beam_fallback():
    a = [OPEN, FREE, CLOSE, END]
    r = select({"one": [{"actions": a}], "picks": {"mean": None}, "beam": []})
    assert r == {"prefix": a, "mean": None}
