from pathlib import Path

import pytest


def test_identifier_arms_reveal_only_the_requested_fields(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from learn_named_seam_context import IdentifierModel
    from learn_panel_seam_context import Example

    x = torch.ones(1, 2, 16)
    x[0, 1, 14:] = torch.tensor([2.0, 3.0])

    def scores(net, data):
        batch = Example(
            data, torch.tensor([[0, 1]]), 2, torch.tensor([0]), torch.tensor([0.0])
        )
        return net(batch)[0].detach()

    for mode in ("anonymous", "named_panels", "named_edges"):
        torch.manual_seed(8)
        net = IdentifierModel(mode, 4)
        base = scores(net, x)
        names, edges = x.clone(), x.clone()
        names[:, :, 14] += 1
        edges[:, :, 15] += 1
        assert torch.equal(base, scores(net, names)) == (mode == "anonymous")
        assert torch.equal(base, scores(net, edges)) == (mode != "named_edges")


def test_folded_length_gate_uses_visible_feature_and_preserves_factor_interval(
    monkeypatch,
):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from calibrate_paired_gather_factors import blend, fit

    # The first factor gives 10 mm excess in the second observed context only.
    rows = [([-1], 0.0, -10.0, 1.0), ([1], 10.0, -10.0, 1.0)] * 20
    constant = fit(rows, False)
    conditional = fit(rows, True)
    assert blend(1.2, 1.5, [-1], constant) == blend(1.2, 1.5, [1], constant)
    assert 1.2 <= blend(1.2, 1.5, [-1], conditional) < 1.23
    assert 1.47 < blend(1.2, 1.5, [1], conditional) <= 1.5


def test_consistency_detaches_clean_teacher_and_ignores_missing_labels(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from train_paired_seam_invariance import consistency

    teacher = (
        torch.zeros(3, 5, requires_grad=True),
        torch.zeros(3, 4, requires_grad=True),
    )
    student = (
        torch.ones(3, 5, requires_grad=True),
        torch.ones(3, 4, requires_grad=True),
    )
    loss = consistency(teacher, student, torch.tensor([0, 4, -100]))
    loss.backward()
    assert all(v.grad is None for v in teacher)
    assert student[1].grad[1, 3] > 0
    assert torch.count_nonzero(student[1].grad) == 1
    assert torch.count_nonzero(student[0].grad[2]) == 0


def test_directed_predictions_exchange_sides_and_ignore_other_batched_garments(
    monkeypatch,
):
    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from learn_panel_seam_context import SeamNet, encode, pack

    panels = [
        {
            "name": name,
            "verts": [[0, 0], [width, 0], [10, 20]],
            "edges": [["line"], ["line"], ["line"]],
        }
        for name, width in (("side", 40), ("hip", 30))
    ]
    a, b = ["side", 0], ["hip", 0]
    original = encode({"panels": panels, "stitches": [[a, b, 0, 40, 30]]})
    reversed_sides = encode({"panels": panels[::-1], "stitches": [[b, a, 0, 30, 40]]})
    torch.manual_seed(5)
    for context in (False, True):
        net = SeamNet(context).eval()
        with torch.no_grad():
            logits, values = net(original)
            scores, quantities = net(pack([original, reversed_sides]))
        torch.testing.assert_close(scores[:1], logits)
        torch.testing.assert_close(scores[1:], logits[:, [0, 2, 1, 4, 3]])
        torch.testing.assert_close(quantities[1:], values[:, [1, 0, 3, 2]])
