import torch
from train_regional_programs import DIM, D, Fusion, parameters, regional


def test_shared_quadrant_mapping_and_independent_cells():
    layer = Fusion()
    a = torch.randn(3, 4, DIM)
    b = torch.zeros(3, D)
    out = layer(torch.cat([a.flatten(1), b], dim=1))
    expected = (layer.region(a).flatten(1) + layer.cells(b)) / 2**0.5
    torch.testing.assert_close(out, expected)
    same = layer(torch.cat([a[:, 0:1].expand(-1, 4, -1).flatten(1), b], dim=1))
    q = (same - layer.cells(b) / 2**0.5).view(3, 4, 96)
    torch.testing.assert_close(q[:, 0], q[:, 3])


def test_matched_initial_states():
    torch.manual_seed(1212)
    a = regional([3, 4])
    torch.manual_seed(1212)
    b = regional([3, 4])
    assert parameters(a) == parameters(b)
    assert a.net(torch.randn(3, 4 * DIM + D)).shape == (3, 7)
