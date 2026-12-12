from itertools import product

import pytest

torch = pytest.importorskip("torch")
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN
from predict_joint_runs import beam, proposals, scores
from train_joint_runs import CountModel
from train_serial_plain import Plain


def test_top8_independent_exact():
    torch.manual_seed(17)
    x = torch.randn(4, 288)
    head = CountModel("independent")
    b = beam(head, x, [1, 1, 2, 1], 30)
    p = head(x[None], torch.zeros(1, 4, dtype=torch.long))[0][0].log_softmax(1)
    choices = product(range(1, 6), repeat=4)
    z = sorted(
        [r for r in choices if r[2] >= 2],
        key=lambda r: -sum(float(p[j, t - 1].detach()) for j, t in enumerate(r)),
    )
    assert b == z[:8]
    assert beam(head, x, [1, 1, 2, 1], 0) == [(1, 1, 2, 1)]
    assert beam(head, x[:0], [], 10) == [()]


def test_selector_and_original():
    net = Plain(1440).eval()
    head = CountModel("joint")
    x = torch.randn(1, 1440)
    raw = [OPEN, FREE, FREE, NEXT, CLOSE, FREE, FREE, FREE, END]
    r = {"seq": raw[:-2] + [END], "image": torch.randn(2, 288)}
    pool = proposals(head, r, raw)
    assert len(pool) == 8 and raw in pool
    a = scores(net, x, pool)
    assert a == pytest.approx([scores(net, x, [s])[0] for s in pool], abs=1e-4)
