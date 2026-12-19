import numpy as np
import torch
from predict_masked_plans import hints, retain
from train_masked_plans import Completion, objective, visibility
from train_typed_links import marginal_loss


def test_empty_mask_matches_unconditional_losses():
    net = Completion(3, [3, 2]).eval()
    x = torch.rand(4, 3)
    parent = torch.tensor([0, 1, 1, 2, 3])
    starts = torch.tensor([0, 1, 3, 4])
    y = torch.tensor([[1, 3], [0, 4], [2, 3], [1, 4]])
    mask = torch.zeros_like(y, dtype=torch.bool)
    assert torch.equal(net(x), net(x, y, mask))
    for marginal in (False, True):
        t = parent[y] if marginal else y
        loss = objective(net, x, t, mask, torch.ones(4, 1), parent, starts, marginal)
        base = marginal_loss(net, x, t, parent, 4) if marginal else net.loss(x, t)
        torch.testing.assert_close(loss, base)


def test_hidden_choice_does_not_change_prediction_or_receive_gradient():
    net = Completion(3, [3, 2]).eval()
    x = torch.randn(2, 3)
    labels = torch.tensor([[0, 3], [1, 4]])
    visible = torch.tensor([[False, True], [True, False]])
    z = net(x, labels, visible)
    assert torch.equal(z, net(x, torch.tensor([[2, 3], [1, 3]]), visible))
    z.sum().backward()
    assert torch.count_nonzero(net.embedding.weight.grad[[0, 2, 4]]) == 0
    assert net.embedding.weight.grad[[1, 3]].abs().sum() > 0


def test_visible_loss_omitted():
    net = Completion(3, [3, 2]).eval()
    y = torch.tensor([[2, 3]])
    loss = objective(
        net,
        torch.ones(1, 3),
        y,
        torch.tensor([[True, False]]),
        torch.tensor([[2.0]]),
        None,
        None,
        False,
    )
    loss.backward()
    grad = net.net[-1].bias.grad
    assert grad[:3].abs().sum() == 0 and grad[3:].abs().sum() > 0


def test_visibility_is_repeatable_and_stratified_at_inference():
    z = [visibility((32, 40), torch.Generator().manual_seed(31)) for _ in range(2)]
    assert all(torch.equal(a, b) for a, b in zip(*z, strict=True))
    mask, scale = z[0]
    assert mask.any() and not mask[(scale == 1).flatten()].any()
    picks = [1, 0, 3, 2, 0, 0]
    assert retain(picks, np.array([0.3, 0.9, 0.6, 0.5, 0.9, 0.1])).tolist() == [
        False,
        True,
        True,
        False,
        False,
        False,
    ]


def test_hint_selection_uses_an_admissible_child():
    ids = np.array([1, 3, 4, 6])
    offsets = np.array([0, 2, 4, 6])
    starts = np.array([0, 1, 3, 4, 5, 6, 7, 8, 9])
    raw = np.array([1.0, 0.3, 0.4, 0.0, 0.5, 1.0, 0.0, 2.0, 0.0])
    merged = np.array([1.0, np.logaddexp(0.3, 0.4), 0.0, 0.5, 1.0, 0.0, 2.0, 0.0])
    norm = np.zeros(4)
    labels, shown = hints(ids, offsets, starts, raw, merged, norm, False)
    assert labels.tolist() == [2, 4, 5, 7] and shown.tolist() == [
        False,
        True,
        False,
        True,
    ]
    labels, shown = hints(ids, offsets, starts, raw, merged, norm, True)
    assert labels.tolist() == [1, 4, 5, 7] and shown.tolist() == [
        True,
        False,
        False,
        True,
    ]


def test_masked_reports_match_archived_and_paired_outcomes():
    from grade_masked_plans import MAIN, STAGES, SUPPORT

    from tests.test_plan_evidence_tables import read

    rows = read("masked_plans")
    effects = read("masked_effects")
    assert len(rows) == 7 * 3 and len(effects) == 6 * len(STAGES) * 3
    indexed = {(r["support"], r["method"]): r for r in rows}
    assert len(indexed) == len(rows)
    for (support, method), r in indexed.items():
        assert r["valid"] + r["rejected"] == r["n"] == SUPPORT[support]
        assert (
            r["valid"]
            >= r["incidence"]
            >= r["oriented"]
            >= r["kind"]
            >= r["donor"]
            >= r["full"]
            >= 0
        )
        assert 0 <= r["exact"] <= r["oriented"] and r["target"] >= r["hits"] >= 0
        assert r["structure_changed"] + r["operation_only"] <= r["n"]
        if method == "original":
            archive = next(
                x
                for x in read("intmetric_" + support)
                if x["plan"] == "typed_1212" and x["reader"] == "original"
            )
            for key in ("kind", "donor", "full", "named", "target"):
                assert r[key] == archive[key]
            assert (
                r["oriented"] == archive["structure"] and r["hits"] == archive["three"]
            )
    for r in effects:
        tag = r["support"]
        k = r["stage"]
        delta = indexed[tag, MAIN][k] - indexed[tag, r["control"]][k]
        assert delta == r["gain"] - r["loss"]
        assert round(delta * 1e6 / SUPPORT[tag]) == r["delta_ppm"]
        assert r["lo_ppm"] <= r["hi_ppm"] and r["cluster_lo"] <= r["cluster_hi"]
