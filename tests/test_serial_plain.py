import pytest

torch = pytest.importorskip("torch")
from anonymous_model import Anonymous
from anonymous_pattern import CLOSE, END, FREE, OPEN
from predict_anonymous import trajectory
from train_serial_plain import SEED, Plain


def test_init_and_zero_signal_equivalence():
    torch.manual_seed(SEED)
    a = Anonymous(10).eval()
    torch.manual_seed(SEED)
    b = Plain(10).eval()
    for k, v in b.state_dict().items():
        assert torch.equal(v, a.state_dict()[k])
    assert not hasattr(b, "intent")
    with torch.no_grad():
        a.drawing[0].weight[:, -10:] = 0
    x = torch.randn(2, 10)
    seq = [[OPEN, CLOSE, FREE, END], [OPEN, FREE, CLOSE, FREE, END]]
    t = torch.nn.utils.rnn.pad_sequence([trajectory(v) for v in seq], batch_first=True)
    t = torch.nn.functional.pad(t, (0, 1))
    lengths = torch.tensor([4, 5])
    coords = torch.randn(2, 5, 14)
    for v, u in zip(b(x, t, lengths), a(x, t, lengths)[:3], strict=True):
        torch.testing.assert_close(v, u)
    labels = torch.zeros(2, 5, 2)
    _, parts = a.objective(x, t, lengths, coords, labels)
    loss, actual = b.objective(x, t, lengths, coords)
    torch.testing.assert_close(actual, parts[:5])
    loss.backward()
    assert torch.count_nonzero(b.drawing[0].weight.grad[:, -10:]) == 0
    assert torch.count_nonzero(b.drawing[0].weight.grad[:, :-10]) > 0
    assert a.propose(x) == b.propose(x)
