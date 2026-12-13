import io

import numpy as np
import torch
from PIL import Image
from pool_fold_bands import bands
from train_fold_bands import Reader, view


def test_differences():
    a = np.full((800, 800), 255, dtype=np.uint8)

    def encode(z):
        with io.BytesIO() as b:
            Image.fromarray(z).save(b, format="PNG")
            return bands(b.getvalue())

    assert not encode(a).any()
    a[:, 400:] = 0
    d = encode(a)
    assert d[1::2].max() > 0 and d[2::2].max() == 0
    np.testing.assert_array_equal(encode(a.T)[2::2], d[1::2].transpose(0, 2, 1))


def test_permissions_and_isolation():
    torch.manual_seed(1212)
    a = torch.randn(3, 9, 32, 32)
    b = view(a, "shift")
    assert torch.equal(b[1, 3:], a[0, 3:]) and torch.equal(b[:, :3], a[:, :3])
    assert torch.equal(view(a, "coarse"), view(b, "coarse"))
    m = Reader().eval()
    z = torch.randn(7, 392)
    idx = torch.tensor([0, 0, 1, 1, 1, 2, 2])
    t = m(a, z, idx)
    a[1] = 0
    u = m(a, z, idx)
    assert torch.equal(t[idx != 1], u[idx != 1])
    assert not torch.equal(t[idx == 1], u[idx == 1])
