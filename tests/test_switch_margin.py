import torch
from train_switch_margin import pack, violations


def test_components_compete_as_whole_edits():
    y = torch.tensor([[0, 2, 4], [0, 2, 4], [0, 2, 4]])
    z = torch.tensor(
        [
            [2.0, 3.0, 4.0, 0.0, 2.0, 1.5],
            [0.0, 1.0, 0.0, 1.0, 1.0, 1.0],
            [4.0, 1.0, 2.0, 0.0, 0.0, 1.0],
        ],
        requires_grad=True,
    )
    rows = [[((0, 1), (1, 3)), ((2, 5),)], [], [((0, 1), (1, 3))]]
    obtained = violations(z, y, pack(rows))
    expected = [
        max(
            [0.0]
            + [
                sum(1 + float(z.detach()[i, v] - z.detach()[i, y[i, g]]) for g, v in p)
                for p in parts
            ]
        )
        for i, parts in enumerate(rows)
    ]
    assert obtained.tolist() == expected == [0.5, 0.0, 0.0]
    obtained.sum().backward()
    assert z.grad[0].tolist() == [0.0, 0.0, 0.0, 0.0, -1.0, 1.0]
    assert not z.grad[1:].any()
    assert not violations(z, y, pack([[], [], []])).any()
