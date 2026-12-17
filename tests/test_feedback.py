import torch
from draw_feedback import compensate


def test_feasible_change_preserved():
    rule = [["ease", 0, 0.1], 0, ["gather", 1, 2.0]]
    start = torch.tensor([[95.0, 95.0], [20.0, 20.0], [20.0, 40.0]])
    actual = torch.tensor([[105.0, 100.0], [10.0, 20.0], [22.0, 44.0]])
    result = compensate(start, actual, rule)
    torch.testing.assert_close(
        result, torch.tensor([[95.0, 95.0], [25.0, 15.0], [20.0, 40.0]])
    )
    torch.testing.assert_close(
        compensate(start, actual, rule, True), 2 * start - actual
    )


def test_error_orthogonal_and_positive():
    start = torch.tensor([[10.0, 20.0], [1.0, 1.0]])
    actual = torch.tensor([[9.0, 22.0], [1.0, 20.0]])
    a = compensate(start, actual, [["gather", 1, 2.0], 0])
    assert a.min() >= 0.1
    torch.testing.assert_close(
        (a - start)[0] @ torch.tensor([1.0, 2.0]), torch.tensor(0.0)
    )
