import torch

from experiments.structure.fit_ease_range import Narrow, model


def test_only_ease_support_changes_at_initialization():
    torch.manual_seed(model.SEED)
    a = model.Predictor()
    torch.manual_seed(model.SEED)
    b = Narrow()
    x = torch.randn(4, 101)
    x[:, -1] = torch.tensor([1.0, 1.0, 0.0, 0.0])
    g = torch.tensor([0, 0, 1, 2])
    args = x, torch.randn(1, 256), g, torch.zeros_like(g)
    w, m, s, l = a(*args)
    v, n, t, h = b(*args)
    assert torch.equal(w, v) and torch.equal(l, h)
    assert torch.equal(m[2:], n[2:]) and torch.equal(s[2:], t[2:])
    assert torch.allclose(n[:2], m[:2] / 5) and (n[:2] < 0.1).all()
    assert torch.allclose(t[:2] - 0.0002, (s[:2] - 0.0002) / 5)


def test_directed_substitutions():
    import pytest

    from experiments.structure.ease_range_draw import variants

    a = [0, ["ease", 0, 0.03], ["gather", 1, 1.3]]
    b = [0, ["ease", 0, 0.08], ["gather", 1, 1.5]]
    c = [0, ["ease", 0, 0.05], ["gather", 1, 1.7]]
    data = {"original": a, "joint": b}
    z = variants(data, c)
    assert z["isolated"] == [0, c[1], b[2]]
    assert z["preserve"] == [0, c[1], a[2]]
    assert z["old_ease"] == [0, b[1], a[2]]
    with pytest.raises(ValueError):
        variants(data, [0, ["ease", 1, 0.05], c[2]])
