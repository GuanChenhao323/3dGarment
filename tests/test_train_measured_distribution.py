import pytest

torch = pytest.importorskip("torch")
from train_measured_distribution import HIGH, LOW, bounded, check_budget, ordered


def test_cap_only_directed_gathers():
    y = torch.tensor([[0.0, 0.0], [1.0, 0.03], [3.0, LOW], [4.0, 2.3]])
    z, count = bounded(y)
    assert count == 1 and torch.equal(z[:3], y[:3])
    assert z[-1, 1] == HIGH and y[-1, 1] > HIGH
    h = torch.arange(4 * 2 * 96).reshape(4, 2, 96)
    feat, target = ordered(h, z)
    assert target.argmax(1).tolist() == [0, 128]
    assert torch.equal(feat[1], h[-1].flip(0).flatten())


@pytest.mark.parametrize("y", [[[3.0, 0.0]], [[4.5, 1.0]], [[4.0, float("inf")]]])
def test_bad_training_data(y):
    with pytest.raises(ValueError):
        bounded(torch.tensor(y))


def test_same_steps_each_epoch():
    a = [{"steps": 1, "n": 3}, {"steps": 2, "n": 7}]
    check_budget(a, [dict(x, n=5) for x in a])
    with pytest.raises(ValueError):
        check_budget(a, a[::-1])
    with pytest.raises(ValueError):
        check_budget(a, a[:1])


def test_adjacent_merge_order_and_ties():
    import numpy as np
    from train_measured_distribution import regroup

    x = [np.array([i]) for i in range(6)]
    sizes = np.array([4, 0, 2, 1, 2, 8])
    result = regroup(x, sizes, 4)
    assert [r.tolist() for r in result] == [[0], [2, 3], [4], [5]]
    merged = regroup(x, sizes, 1)
    assert merged[0].tolist() == [0, 2, 3, 4, 5]
    with pytest.raises(ValueError):
        regroup(x, sizes, 6)
