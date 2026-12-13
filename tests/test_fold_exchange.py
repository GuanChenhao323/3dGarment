import numpy as np
import torch
from exchange_fold_bands import MODES, predictions, swap
from train_fold_bands import Reader


def test_permitted_paths():
    x = torch.arange(3 * 9 * 32 * 32, dtype=torch.float32).reshape(3, 9, 32, 32)
    frozen = x.clone()
    for k in MODES:
        v = swap(x, 1, k)
        for j in range(3):
            coarse = x[j if k in ("coarse", "direct", "whole", "low_whole") else 1, :3]
            detail = x[j if k in ("fine", "direct", "whole") else 1, 3:]
            assert torch.equal(v[j, :3], coarse)
            assert torch.equal(
                v[j, 3:], torch.zeros_like(detail) if k == "low_whole" else detail
            )
    assert torch.equal(frozen, x)


def test_paired_directions():
    torch.manual_seed(1212)
    x = torch.randn(4, 9, 32, 32)
    z = torch.randn(4, 2, 392)
    readers = {"multi": Reader().eval(), "coarse": Reader().eval()}
    with torch.no_grad():
        p = predictions(x, z, readers)
    assert p.shape == (4, 4, 2, len(MODES))
    idx = np.arange(4)
    assert np.all(p[idx, idx, :, :-1] == p[idx, idx, :, 0:1])
    assert np.array_equal(
        p[:, :, :, MODES.index("direct")],
        p[:, :, :, MODES.index("endpoint")].transpose(1, 0, 2),
    )
    for k in ("whole", "low_whole"):
        v = p[:, :, :, MODES.index(k)]
        assert np.all(v == v[:1])
