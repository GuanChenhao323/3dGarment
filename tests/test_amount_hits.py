import pytest
import torch
from train_amount_hits import GRID, MODES, K, collect, decode, objective, support


def test_threshold_and_direction():
    y = -torch.log1p(-GRID[52])
    t = support(torch.tensor([100.0, 400.0]), y.expand(2))
    assert t[:, 52].sum() == 2 and t[0, 54] and not t[1, 54]
    with pytest.raises(ValueError):
        support(torch.tensor([0.0]), y[None])
    a = torch.arange(4 * 98).float().view(4, 98)
    x, _ids, h, m = collect(
        [
            (
                a,
                None,
                torch.tensor([[0, 1], [2, 3]]),
                None,
                None,
                torch.tensor([[4.0, y]]),
                torch.tensor([[100.0, 400.0]]),
            )
        ]
    )
    assert torch.equal(x[0, :98], a[2]) and torch.equal(m[0], t[1]) and h.argmax() == 52


def test_distinct_decisions():
    z = torch.full((1, K), -30.0)
    z[0, [1, 4, 11]] = torch.tensor([2.0, 1.9, 1.9])
    z.requires_grad_()
    for m in MODES:
        assert (
            abs(decode(z, m)[0] - 1 / (1 - GRID[1 if m.endswith("_hit") else 4])) < 1e-9
        )
        v = objective(z, torch.zeros_like(z).scatter_(1, torch.tensor([[5]]), 1.0), m)
        assert torch.isfinite(torch.autograd.grad(v, z)[0]).all()


def test_shift_changes_only_direct_input():
    from draw_amount_hits import amount_inputs

    x = torch.randn(2, 392)
    norm = {"edge": (torch.zeros(392), torch.ones(392))}
    w = torch.arange(3.0)[:, None].expand(-1, 1440)
    assert amount_inputs("shift_hit", x, 0, w, norm).eq(2).all()
    assert amount_inputs("cells_hit", x, 0, w, norm).eq(0).all()
    assert torch.equal(
        amount_inputs("edge_law", x, 1, w, norm),
        amount_inputs("edge_hit", x, 0, w.flip(0), norm),
    )


def test_request_error_uses_only_correct_donors():
    from grade_amount_hits import measurements, numbers

    op = ["gather", ["a", 1], ["b", 3], 2.0]
    cases = [(j, 0, op, 120.0) for j in range(4)]
    codes = [["gather", 0, 2.0], ["gather", 1, 2.0], 0, ["gather", 0, 1.5]]
    z = measurements(cases, codes, None, None)
    assert z["errors"] == pytest.approx([0, 20])
    assert z["request"] == [1, 0, 0, 0]
    z["projected"] = [1, 0, 1, 0]
    t = numbers({"scores": {"m": {}}, "stages": {"m": z}}, "m")
    assert t == {"request": 1, "closed": 0, "projected": 2, "correct_post": 1}


def test_mass_readout_at_unequal_lengths():
    from read_amount_hits import decisions

    z = torch.full((2, K), -100.0)
    z[:, 1] = 0.6
    z[:, 12:14] = 0.2
    d = decisions(z, torch.tensor([100.0, 2000.0]), "cells_law")
    assert d["mode"][0][0] == d["window"][1][0] == 1
    # At 100 mm a 3 mm radius spans six bins on either side. Center 7
    # covers all three peaks, including bin 1, though its own mass is tiny.
    assert d["window"][0][0] == 7
    assert d["window"][0][1] == pytest.approx(1.0)
    assert d["window"][0][1] > d["mode"][0][1]
    assert set(decisions(z, torch.tensor([100.0, 2000.0]), "cells_hit")) == {"hit"}


def test_calibration_and_group_bootstrap():
    from score_amount_hits import METHODS, cluster, observe

    obs = observe(dict.fromkeys(METHODS, (2.0, 0.8)), 120.0, 2.0)
    assert obs["cells_hit"] == pytest.approx([1, 0, 0.8, 0.04, 0])
    x = cluster([[1, 1], [3, 0]])
    assert x.shape == (1, 3) and x[0].tolist() == [0.25, 0.0, 1.0]


def test_action_pair_uses_real_donor():
    from probe_amount_actions import MODES, match

    obs = {k: [1, 0.0, 0.9, 0.01, 0] for k in MODES}
    records = [{"stitch": 7, "kind": "other_gather", "metrics": obs}]
    source = [{"stitch": 7, "gt": [["b", 2], ["a", 1]]}]
    correct = {("a", 1): {"pred": obs, "recv": ("b", 2)}}
    assert match(records, source, correct)[0]["teacher"] == obs
    with pytest.raises(ValueError):
        match(records, source, {})
