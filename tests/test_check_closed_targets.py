import torch
from check_closed_targets import ARMS, COMPARISONS, targets


def test_declaration():
    x = torch.tensor([[110.0, 100.0], [40.0, 80.0], [31.0, 54.0], [91.0, 111.0]])
    z = targets(x, [0, ["gather", 1, 1.2], ["gather", 0, 1.3], ["ease", 1, 0.05]])
    torch.testing.assert_close(
        z[:, 0] / z[:, 1], torch.tensor([1.0, 1 / 1.2, 1.3, 1.0])
    )
    assert x[0, 0] == 110.0


def test_coverage():
    assert {m for p in COMPARISONS for m in p} == set(ARMS)
