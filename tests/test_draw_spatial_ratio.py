import pytest
import torch
from draw_spatial_ratio import MODES, estimates, substitute


def test_roles():
    p = [0, ["gather", 0, 2.0], ["gather", 1, 1.3]]
    q = substitute(p, [(1, 0), (2, 1)], [1.1, 3])
    assert q == [0, ["gather", 0, 1.1], ["gather", 1, 3]]
    assert p[1][2] == 2
    with pytest.raises(ValueError):
        substitute(p, [(1, 1), (2, 1)], [1.1, 3])
    with pytest.raises(ValueError):
        substitute(p, [(1, 0), (2, 1)], [1.1])


def test_shift_changes_cells_only():
    seen = []

    def model(z, means, cell, ids, head):
        seen.append((z.clone(), cell.item(), head))
        return torch.zeros(len(z), 257)

    f = torch.randn(2, 2, 392), torch.randn(392)
    m = {"common": model, "local": model}
    v = estimates(
        f, m, torch.tensor([[7], [11], [23]]), 1, [(1, 0)], [[5, 20], [55, 40]]
    )
    assert list(v) == list(MODES)
    assert [s[1:] for s in seen] == [(7, "common"), (7, "local"), (23, "local")]
    assert all(torch.equal(s[0][0], f[0][1, 0]) for s in seen)
    assert v["modal"] == [1.1]
