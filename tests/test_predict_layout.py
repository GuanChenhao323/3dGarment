import pytest

torch = pytest.importorskip("torch")
from compare_layout import compare
from panel_slots import ARMS
from predict_layout import draw
from predict_slots import predict
from slot_net import SlotNet


def test_frozen_predictions():
    torch.manual_seed(33)
    x = torch.randn(1, 10)
    nets = {a: SlotNet(10).eval() for a in ARMS}
    for a in ARMS:
        with torch.no_grad():
            nets[a].count.bias[1] = 100
            nets[a].length.bias[1] = 100
            nets[a].free.bias.fill_(-100)
        d, r = predict(nets, x, a, 1)
        assert d["sizes"] == [4, 4] and d["pairs"]
        assert draw(nets, x, a, [4, 4], 1) == {"draw": d, "rules": r}
    assert draw(nets, x, "plain", [40] * 40, 1)["rules"]["status"] == "limit"


def test_paired_failures():
    def row(x, y, z):
        return dict(
            unseen=z,
            **{
                a: {
                    "image": {"exact": x, "ordered": x},
                    "greedy": {"exact": y, "ordered": y},
                }
                for a in ARMS
            },
        )

    table = compare([row(1, 0, 1), row(0, 1, 1), row(0, 1, 0)])
    assert len(table) == 18
    assert table[-1]["exact_gain"] == table[-1]["exact_loss"] == 1
    assert table[1]["ordered_gain"] == 2
