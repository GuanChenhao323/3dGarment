"""Check that partner context crosses the correct seam, including in a multi-design batch."""

import torch
from train_panel_context import DIM, MODES, PANEL, WIDTH, augment, masked, topology


def example():
    a = torch.zeros(7, WIDTH)
    a[:, 96:98] = torch.asinh(
        torch.tensor(
            [
                [0.0, 0.0],
                [2.0, 0.0],
                [0.0, 1.0],
                [0.0, 0.0],
                [0.0, 1.0],
                [1.0, 1.0],
                [1.0, 0.0],
            ]
        )
    )
    idx = torch.tensor([[0, 1], [3, 4]])
    return a, idx, torch.tensor([[2.0, 1.0]])


def test_addresses():
    a, idx, r = example()
    t = topology([3, 4], idx, 7)
    z = augment(a, idx, r, t)
    assert z.shape == (7, DIM)
    p = WIDTH + PANEL
    assert torch.equal(z[0, p + PANEL : p + 2 * PANEL], z[3, WIDTH:p])
    assert torch.equal(z[4, p : p + PANEL], z[0, WIDTH:p])
    assert z[2, -4:].sum() == 0
    assert not z[2, p:-8].any()
    assert z[0, -7] == 0.5 and z[4, -8] == -0.5
    assert z[0, -6:].tolist() == [1, 0, 0, 0, 0, 1]
    assert z[3, -6:].tolist() == [0, 1, 0, 0, 1, 0]
    swapped = augment(a, idx.flip(0), r.flip(1), topology([3, 4], idx.flip(0), 7))
    assert torch.equal(z, swapped)


def test_information_and_batch():
    a, idx, r = example()
    t = topology([3, 4], idx, 7)
    z = augment(a, idx, r, t)
    neutral = augment(a, idx, torch.ones_like(r), t)
    for m in MODES:
        assert torch.equal(masked(z, m), masked(neutral, m)) == (m != "feed")
    assert not masked(z, "own")[:, WIDTH + PANEL :].any()
    b = torch.cat([a, a])
    j = torch.cat([idx, idx + 7])
    full = augment(
        b, j, torch.cat([torch.ones_like(r), r]), topology([3, 4] * 2, j, 14)
    )
    assert torch.equal(full, torch.cat([neutral, z]))
