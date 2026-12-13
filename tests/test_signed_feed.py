import math

import torch
from train_signed_feed import (
    HIGH,
    LOW,
    Feed,
    K,
    decode,
    distribution,
    encode_label,
    loss,
    ordered,
)


def test_physical_score():
    y = torch.tensor(
        [[0.0, 0.0], [3.0, math.log(1.1)], [4.0, math.log(3.0)]], dtype=torch.double
    )
    t, law = encode_label(y)
    role = torch.eye(3, dtype=y.dtype)
    bins = law[:, None].expand(-1, 2, -1)
    torch.testing.assert_close(
        distribution(role, bins).sum(1), torch.ones(3, dtype=y.dtype)
    )
    for joint in (False, True):
        torch.testing.assert_close(
            ordered(role, bins, t, law, joint), torch.zeros(3, dtype=y.dtype)
        )
    wrong = ordered(role.flip(1), bins, t, law, True)
    torch.testing.assert_close(wrong, torch.tensor([LOW, 0.0, HIGH], dtype=y.dtype))
    p = torch.tensor([[0.0, 0.0, 1.0]], dtype=y.dtype)
    torch.testing.assert_close(
        ordered(p, bins[:1], t[1:2], law[1:2], True),
        torch.tensor([2 * LOW], dtype=y.dtype),
    )


def test_side_equivariance():
    torch.manual_seed(7)
    net = Feed()
    x = torch.randn(3, 2, 392)
    a, b = net(x)
    c, d = net(x.flip(1))
    torch.testing.assert_close(a[:, [0, 2, 1]], c)
    torch.testing.assert_close(b.flip(1), d)
    y = torch.tensor([[1.0, 0.0], [3.0, 0.17], [4.0, 0.44]])
    swap = torch.tensor([[2.0, 0.0], [4.0, 0.17], [3.0, 0.44]])
    for joint in (False, True):
        torch.testing.assert_close(loss((a, b), y, joint), loss((c, d), swap, joint))
    z = torch.zeros(3, 2, K)
    z[1, 0, 0] = 50
    z[2, 1, -1] = 50
    codes, _, _ = decode((torch.eye(3), z))
    assert codes == [0, ["gather", 0, 1.1], ["gather", 1, 3.0]]
