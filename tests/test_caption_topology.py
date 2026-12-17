import pytest
import torch
from train_caption_topology import SEED, WIDTH, Slots, create, fuse, rotate


def test_equal_start():
    vocab = [[(), (1,)], [(), (2,), (1,)]]
    x = torch.randn(4, 8)
    w = torch.randn(4, WIDTH)
    torch.manual_seed(SEED)
    base = Slots(8, vocab).eval()
    extended = create(8, vocab).eval()
    torch.testing.assert_close(base.net(x), extended.net(fuse(x, w)))
    assert not extended.net[0].weight[:, 8:].any()
    assert (
        sum(p.numel() for p in extended.parameters())
        - sum(p.numel() for p in base.parameters())
        == 384 * WIDTH
    )


def test_misalignment_and_missing():
    w = torch.zeros(6, WIDTH)
    for i in (0, 1, 3, 4):
        w[i, i] = 1
    a = rotate(w)
    assert torch.equal(a, w[[3, 4, 2, 0, 1, 5]])
    z = fuse(torch.zeros(6, 1440), a)
    assert z.shape == (6, 1440 + WIDTH)
    torch.testing.assert_close(
        z.square().sum(1), torch.tensor([360.0, 360.0, 0.0, 360.0, 360.0, 0.0])
    )
    with pytest.raises(ValueError, match="shape"):
        fuse(z[:5], a)
