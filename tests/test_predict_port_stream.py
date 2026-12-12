import numpy as np
from anonymous_pattern import CLOSE, END, LIMIT, NEXT, OPEN
from predict_port_stream import fill, restore
from train_port_stream import factor


def test_isolated_and_single():
    e = [NEXT, OPEN, NEXT, CLOSE, END]
    s = np.zeros((len(e), 6))
    s[:, 0] = 4
    s[[1, 4], 2] = 3
    assert fill(e, s) == [3, 2, 0, 0, 2]
    v = restore({}, e, s)
    assert v["status"] == "ok"
    assert factor(v["actions"]) == (e, v["gaps"])


def test_overflow_rejected():
    e = [NEXT] * 80 + [OPEN, CLOSE, END]
    s = np.zeros((len(e), 6))
    s[:, 5] = 1
    v = restore({}, e, s)
    assert v["status"] == "overflow" and not v["actions"]
    assert len(e) + sum(v["gaps"]) > LIMIT
