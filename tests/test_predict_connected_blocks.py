import torch
from seam_fragments import encode

from experiments.structure import predict_connected_blocks as m


def test_rank():
    x = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 3.0]])
    assert m.neighbors(x, x[[0, 2]]) == [[0, 1, 2], [2, 0, 1]]


def test_rotate():
    def chain(n):
        return encode([4] * n, [(4 * i + 1, 4 * i + 4, 0) for i in range(n - 1)])

    z = m.generate(chain(4), [chain(6), chain(7)], [0], [1])
    for k, v in z.items():
        assert v["items"] and all(
            item["donor"] == 1 + int(k.startswith("shift")) for item in v["items"]
        )
