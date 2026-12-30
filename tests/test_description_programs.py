import torch

from experiments.structure import train_description_programs as fit


def test_separate_text_and_local_windows():
    torch.manual_seed(12)

    class Image(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.global_net = torch.nn.Sequential(
                torch.nn.Linear(5, 384),
                torch.nn.LayerNorm(384),
                torch.nn.Linear(384, 9),
            )
            self.local = torch.nn.Linear(5, 9)

    image = Image()
    joint = fit.OptionalText(image)
    x = torch.randn(8, 5)
    t = torch.randn(8, fit.text.WIDTH)
    t[::2] = 0
    base = image.global_net(x) + image.local(x)
    inp = fit.join(x, t)
    assert torch.equal(base, joint(inp))
    joint(inp).sum().backward()
    assert joint.words.weight.grad.abs().sum() > 0
    with torch.no_grad():
        joint.words.weight.normal_()
        out = joint(inp)
        assert torch.equal(out[::2], base[::2])
        assert not torch.equal(out[1::2], base[1::2])
        assert torch.equal(out, joint(inp, fit.join(x, t.roll(1, 0))))
        assert torch.equal(joint(fit.join(x, torch.zeros_like(t))), base)


def test_permutation_keeps_missing_positions():
    t = torch.arange(12.0).reshape(6, 2)
    t[[1, 5]] = 0
    assert torch.equal(fit.text.rotate(t), t[[3, 1, 4, 0, 2, 5]])
