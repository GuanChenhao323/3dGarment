import pytest

torch = pytest.importorskip("torch")
from anonymous_pattern import VOCAB
from train_visual_query import MODES, QueryHead


def test_query_and_frozen_control():
    x = torch.randn(2, 1440)
    h = torch.randn(2, 6, 96)
    sizes = []
    for mode in MODES:
        torch.manual_seed(1212)
        m = QueryHead(mode)
        cells = m.cells(x)
        read = m.attend(h, cells, h[:, :1])
        assert torch.allclose(read[:, 0], read[:, 1]) == (mode == "pooled")
        z = m(h, cells, h[:, :1])
        assert tuple(z.shape) == (2, 6, VOCAB) and z.abs().max() == 0
        with torch.no_grad():
            m.readout[-1].weight.fill_(0.01)
        rolling = torch.cat(
            [m(h[:, i : i + 1], cells, h[:, :1]) for i in range(h.size(1))], 1
        )
        assert torch.allclose(m(h, cells, h[:, :1]), rolling, atol=1e-5)
        sizes.append(sum(p.numel() for p in m.parameters()))
    assert sizes[0] == sizes[1]
