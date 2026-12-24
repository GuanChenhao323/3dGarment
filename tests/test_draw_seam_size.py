import torch

from experiments.structure import draw_seam_size as draw


def example():
    before = torch.tensor([[30.0, 40.0], [105.0, 100.0], [120.0, 90.0]])
    rules = [0, ["ease", 0, 0.1], ["gather", 1, 1.5]]
    x = torch.randn(12, 98)
    idx = torch.arange(12).reshape(-1, 2)
    models = {m: draw.fit.Head() for m in draw.fit.MODES}
    return before, rules, x, idx, models


def test_fixed_rules_and_projection():
    args = example()
    before = args[0]
    out = draw.allocate_all(*args)
    assert tuple(out) == draw.ARMS
    assert out["original"][0].tolist() == [35.0, 35.0]
    assert torch.equal(out["original"][1], before[1])
    for name, goal in out.items():
        torch.testing.assert_close(
            goal[:, 1] / goal[:, 0], torch.tensor([1.0, 1 / 1.05, 1.5])
        )
        if name != "original":
            torch.testing.assert_close(goal.norm(dim=1), before.norm(dim=1))
    assert out["raw"][0, 0] > out["original"][0, 0]


def test_rejection_does_not_affect_other_arms():
    args = example()
    with torch.no_grad():
        args[-1]["side"].layers[-1].bias.fill_(float("nan"))
        args[-1]["pair"].layers[-1].bias.fill_(1)
        out = draw.allocate_all(*args)
    assert out["side"] is None
    assert (out["pair"] > out["raw"]).all()
    assert torch.isfinite(out["original"]).all()
