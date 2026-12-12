import numpy as np
import pytest
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN
from fragment_pool import NORMALIZE, entry, proposals, witness
from layout_control import read_plan


def sample(n, m, high):
    return bytes(
        [OPEN + 2 * high + 1]
        + [FREE] * (n - 1)
        + [NEXT]
        + [FREE] * (m - 1)
        + [CLOSE, END]
    )


def test_splice_and_direction():
    rows = [entry(sample(3, 4, 1)), entry(sample(4, 3, 0)), entry(sample(3, 4, 0))]
    known = {r.key for r in rows}
    order = np.array([0, 1, 2])
    full, mix = proposals(rows, known, order)
    assert len(full) == 2 and len(mix) == 4
    assert mix[2][0] == sample(3, 3, 1)
    assert read_plan(mix[2][0]) == ([3, 3], ((0, 5, 1),))
    for t, info in mix:
        assert witness(rows, order, info) == t
        assert (t.translate(NORMALIZE) in known) == (len(info) == 1)
    with pytest.raises(ValueError):
        witness(rows, order, (0, 1, 4, 5, 0))


def test_padding_and_ranking():
    torch = pytest.importorskip("torch")
    from anonymous_model import Anonymous
    from predict_anonymous import trajectory
    from predict_fragments import choose, scores

    torch.manual_seed(11)
    net = Anonymous(16).eval()
    x = torch.randn(1, 16)
    paths = [sample(3, 4, 1), sample(8, 5, 0)]
    s = scores(net, x, paths)
    with torch.no_grad():
        for t, v in zip(paths, s, strict=True):
            a = trajectory(list(t))[None]
            logits = net(x, a, torch.tensor([len(t)]))[0]
            expected = logits.log_softmax(-1)[0, torch.arange(len(t)), a[0, :, 0]].sum()
            assert v == pytest.approx(float(expected), abs=1e-5)
    assert choose([-8, -9], paths, [0, 1], True) == 1
    assert choose([-8, -9], paths, [0, 1], False) == 0
