import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
torch = pytest.importorskip("torch")
from train_parallel_quotas import Parallel


def test_parallel_batch():
    torch.manual_seed(99)
    m = Parallel(7).eval()
    x = torch.randn(3, 7)
    sizes = torch.tensor([3, 1, 4])
    y = torch.randint(0, 5, (3, 4, 3))
    terms = m.loss(x, y, sizes)
    z = m.image(x)
    logits = torch.cat(
        [m.fields(z[i : i + 1], n.item())[0] for i, n in enumerate(sizes)]
    )
    wanted = torch.cat([r[:n] for r, n in zip(y, sizes, strict=True)])
    truth = torch.nn.functional.cross_entropy(logits.flatten(0, 1), wanted.flatten())
    torch.testing.assert_close(terms[1], truth)
    torch.testing.assert_close(
        terms[0], torch.nn.functional.cross_entropy(m.count(z), sizes - 1)
    )
    terms.sum().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()
    )
