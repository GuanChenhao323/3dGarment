import pytest
import torch
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN
from audit_panel_words import expand, vocabulary, words
from train_panel_sequence import PanelPlan, encode, examples, scheduled


def fixture():
    seq = [OPEN, FREE, OPEN, NEXT, CLOSE, FREE, CLOSE, END]
    ws = words(seq)
    lex = vocabulary([ws], 1)
    return seq, examples(ws, lex), {v: k for k, v in lex.items()}


def test_all_paths():
    seq, r, rev = fixture()
    for a, b in [(1, 1), (1, 0), (0, 1), (0, 0)]:
        z = encode(r, [a, b])
        assert expand(z[:, 0].tolist(), rev) == seq
        assert z[4 if a else 1, 1:].tolist() == [1, 0, 2]
        assert z[-1].tolist() == [END, 2, 0, 0]
    with pytest.raises(ValueError):
        encode(r, [True])


def test_schedule():
    _, r, _ = fixture()
    data = [r] * 250
    assert scheduled(data, "edge", 0)[1] == 500
    for e in range(2):
        n = scheduled(data, "mixed", e)[1]
        assert 50 < n < 150 and n == scheduled(data, "mixed", e)[1]
    assert scheduled(data, "mixed", 0)[1] != scheduled(data, "mixed", 1)[1]


def test_causal():
    _, r, rev = fixture()
    z = encode(r, [False, True])[None]
    dim = CLOSE + 1 + len(rev)
    net = PanelPlan(4, dim).eval()
    x = torch.randn(1, 4)
    out = net(x, z, None)
    assert out.shape == (1, z.size(1), dim)
    z[:, 0, 0] = OPEN
    torch.testing.assert_close(out[:, 0], net(x, z, None)[:, 0])
