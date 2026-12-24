from types import SimpleNamespace

import pytest
import torch

from experiments.structure import pair_magnitude as s


def test_factor_cross():
    raw = torch.tensor([[110.0, 80.0], [130.0, 90.0]])
    ray = torch.tensor([[1.0, 1.4], [1.0, 1.0]])
    actual = torch.tensor([[200.0, 280.0], [30.0, 30.0]])
    z = s.goals(raw, [0, ["gather", 0, 1.2]], ray, actual)

    def mag(x):
        return x.norm(dim=1)

    def ratio(x):
        return x[:, 1] / x[:, 0]

    torch.testing.assert_close(mag(z["direction"]), mag(z["predicted"]))
    torch.testing.assert_close(mag(z["magnitude"]), mag(actual))
    torch.testing.assert_close(ratio(z["magnitude"]), ratio(z["predicted"]))
    torch.testing.assert_close(z["both"], actual)
    for k in ("direction", "global", "project"):
        torch.testing.assert_close(ratio(z[k]), ratio(ray))
    torch.testing.assert_close(z["global"].norm(), actual.norm())
    torch.testing.assert_close(
        (ray * (raw - z["project"])).sum(dim=1), torch.zeros(2), atol=2e-5, rtol=0
    )
    with pytest.raises(ValueError):
        s.goals(raw, [0, 0], ray, actual * 0)


@pytest.mark.parametrize("pair", [[0.0, 12.0], [12.0, 0.0]])
def test_one_zero_length_retains_pair(pair):
    raw = torch.tensor([[7.0, 4.0]])
    ray = torch.ones_like(raw)
    z = s.goals(raw, [0], ray, torch.tensor([pair]))
    assert z["both"].norm().item() == pytest.approx(12.0)
    assert z["both"][0, 0] == z["both"][0, 1]
    torch.testing.assert_close(z["predicted"], torch.full_like(raw, 5.5))
    with pytest.raises(ValueError):
        s.goals(raw, [0], ray, torch.tensor([[-1.0, 12.0]]))


def test_reference_order():
    a, b = ("a", 0), ("b", 0)
    mapping = {a: b, b: a}
    gt = SimpleNamespace(
        edge=lambda e: SimpleNamespace(length=lambda: 100 if e == a else 80)
    )
    ray, actual = s.transfer(
        [(a, b, 0)], mapping, {(a, b): ("gather", a, 1.25, 80)}, gt
    )
    assert ray.tolist() == [[1, 1.25]]
    assert actual.tolist() == [[80, 100]]
    ray, _ = s.transfer([(a, b, 0)], mapping, {(a, b): ("ease", b, 0.1, 100)}, gt)
    assert ray.tolist() == [[1, 1]]


def test_gate_hierarchy():
    z = {
        k: {"located": n + 10, "combined": n}
        for k, n in zip(
            ("predicted", "direction", "both", "global"), (1, 6, 16, 11), strict=True
        )
    }
    assert s.decision(z)["scale_first"]
    z["both"]["located"] = 21
    assert s.decision(z)["direction_first"]
    z["direction"]["combined"] = 5
    assert s.decision(z)["inspect"]


def test_reject():
    assert not any(s.flags(None).values())
    assert s.flags({"rms": 20, "bad": 0, "cut": 0})["combined"]
    assert not s.flags({"rms": 20, "bad": 1, "cut": 0})["combined"]
