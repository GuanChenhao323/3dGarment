import numpy as np
import torch

from experiments.structure import fit_packed_image as fit


def test_structural_targets_ignore_commands_and_handle_reversed_seams():
    s = fit.stream
    seq = [s.OPEN + 3, s.OPEN, s.FREE, s.NEXT, s.CLOSE + 1, s.FREE, s.CLOSE, s.END]
    labels = np.zeros((8, 2), np.float32)
    labels[0] = [4, 0.4]
    p = fit.targets(seq)
    t = fit.targets(seq, labels)
    assert np.array_equal(t[:, :4], p[:, :4])
    assert not p[:, 4:].any()
    assert t[:, 0].tolist() == [0, 0, 1, 0, 0, 1]
    assert t[:, 1].tolist() == [2, 1, 0, 1, 0, 2]
    assert t[:, 2].tolist() == [3, 5, -1, 0, -1, 1]
    assert t[3, 3] == 1 and np.array_equal(t[3, 4:], labels[0])


def test_same_losses_until_declarations():
    torch.set_num_threads(1)
    torch.manual_seed(1212)
    net = fit.Generator()
    xs = torch.randn(2, 4 * fit.reg.DIM + fit.reg.D)
    s = fit.stream
    row = torch.from_numpy(fit.targets([s.OPEN, s.CLOSE, s.FREE, s.END]))
    y = torch.stack([torch.cat([row, row]), torch.cat([row, torch.zeros_like(row)])])
    y[0, 0, 4:] = torch.tensor([3.0, 0.2])
    k = torch.zeros(2, 6, dtype=torch.long)
    g = torch.zeros(2, 6, 14)
    out = net(xs, torch.tensor([6, 3]))
    a = fit.objective(out, y, k, g, "plain")
    b = fit.objective(out, y, k, g, "program")
    assert torch.equal(a, b[:7]) and len(b) == 9
    b.sum().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()
    )
    assert net(xs)[1].min() >= 3
