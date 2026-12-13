import torch
from guide_openings import CLOSE, GAIN, OPEN, Contrast, adjust
from train_port_stream import Plan


def test_odds():
    torch.manual_seed(6)
    a, b = torch.randn(2, 5, 31, dtype=torch.double)
    v = adjust(a, b, "open")
    assert torch.equal(v[:, :OPEN], a[:, :OPEN])
    assert torch.equal(v[:, CLOSE:], a[:, CLOSE:])

    def odds(z):
        return z.softmax(1)[:, OPEN:CLOSE].sum(1).logit()

    torch.testing.assert_close(odds(v), odds(a) + GAIN * (odds(a) - odds(b)))
    torch.testing.assert_close(v[:, OPEN:CLOSE].softmax(1), a[:, OPEN:CLOSE].softmax(1))


def test_branch_history():
    torch.manual_seed(17)
    net = Plan(6).eval()
    w = Contrast(net, torch.randn(1, 48), "open").eval()
    x = w.image(torch.randn(4, 6))
    tokens = torch.randint(1, 9, (4, 5))
    counts = torch.randint(0, 3, (4, 5, 3))
    p = torch.tensor([3, 1, 1, 2])
    _, s = w.forward_plan(w.features(x, tokens[:, :4], counts[:, :4]), None)
    out, _ = w.forward_plan(
        w.features(x[p], tokens[p, 4:], counts[p, 4:]), tuple(z[:, p] for z in s)
    )
    expected = [
        net.forward_plan(t)[0][:, -1] for t in w.features(x[p], tokens[p], counts[p])
    ]
    torch.testing.assert_close(out[:, 0], torch.cat(expected, 1))
