import pytest
import torch
from train_panel_hierarchy import ARMS, Hierarchy, model

PANELS = [
    [(), (0, 0, 0), (0, 0, 1), (0, 1, 0), (1, 0, 0, 0), (1, 1, 0, 0)],
    [(), (1, 0, 0)],
]


@pytest.mark.parametrize("mode", ARMS)
def test_normalized_paths_and_no_leak_to_pairs(mode):
    head = Hierarchy(PANELS, mode)
    z = torch.randn(5, 12, requires_grad=True)
    q = head(z)
    for part in (q[:, :6], q[:, 6:8]):
        assert torch.allclose(part.exp().sum(-1), torch.ones(5))
    assert torch.equal(z[:, 8:], q[:, 8:])
    w = head.basis.to_dense()
    assert torch.allclose(
        w.T @ w,
        torch.diag(torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0])),
        atol=1e-6,
    )
    q[:, 2].sum().backward()
    assert z.grad[:, 0].abs().min() > 0 and (z.grad[:, 5:] == 0).all()


def test_uniform_internal_decisions_and_leaf_identity():
    z = torch.zeros(1, 8)
    d = Hierarchy(PANELS, "degree")
    s = Hierarchy(PANELS, "size")
    assert d(z).exp()[0].tolist() == pytest.approx(
        [0.5, 1 / 6, 1 / 24, 1 / 24, 1 / 12, 1 / 6, 0.5, 0.5]
    )
    assert s(z).exp()[0].tolist() == pytest.approx(
        [0.5, 1 / 8, 1 / 16, 1 / 16, 1 / 8, 1 / 8, 0.5, 0.5]
    )
    r = Hierarchy(PANELS, "random")
    assert torch.equal(d.basis.to_dense(), r.basis.to_dense())
    assert torch.equal(d(z).sort().values, r(z).sort().values)
    with pytest.raises(ValueError):
        Hierarchy([[(), (1, 0), (1, 0)]], "degree")


def test_loss_is_joint_probability_and_weights_replay():
    keys = [("a",), ("b",), ("a", "b")]
    vocab = [*PANELS, [(), ((1, 0, 0),)]]
    a = model(7, keys, vocab, "degree").eval()
    b = model(7, keys, vocab, "random").eval()
    b.load_state_dict(a.state_dict(), strict=True)
    x = torch.randn(3, 7)
    y = torch.tensor([[1, 7, 8], [0, 6, 8], [3, 7, 9]])
    z = a.net(x)
    expected = (
        z[:, :8].gather(1, y[:, :2]).sum(1)
        + z[:, 8:].log_softmax(-1).gather(1, y[:, 2:] - 8).flatten()
    )
    assert torch.allclose(a.loss(x, y), -expected.mean(), atol=1e-6)


def test_local_degree_pools_subdivisions_and_ignores_absence():
    import numpy as np
    from grade_panel_hierarchy import mode

    z = np.log([0.8, 0.04, 0.03, 0.03, 0.03, 0.07])
    assert mode(PANELS[0], z, "degree") == 1
    assert mode(PANELS[0], z, "counts") == (4, 2)
    assert mode(PANELS[0], z, "mask") == (1, 1, 0, 0)


def test_all_failures_retained_in_local_switch_audit():
    from grade_panel_hierarchy import pipeline

    rows = []
    for j in range(5):
        a = {
            "local_degree": 1,
            "valid": int(j > 0),
            "presence": int(j > 1),
            "degree": int(j > 2),
            "incidence": int(j == 4),
        }
        rows.append({"scores": {"degree": a, "flat": {"local_degree": 0}}})
    pos, neg = pipeline(rows, "degree", "flat", "degree")
    assert pos["n"] == 5 and neg["n"] == 0
    assert all(
        pos[k] == 1
        for k in ("failed", "roster", "changed", "wrong_graph", "retained_graph")
    )
