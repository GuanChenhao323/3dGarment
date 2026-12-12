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
