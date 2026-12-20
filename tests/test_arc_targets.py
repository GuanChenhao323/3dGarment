import numpy as np
import torch
from predict_arc_targets import lengths, predict
from train_arc_targets import Head, actions, descriptors, interval_loss


def test_grid_coverage():
    y = torch.tensor(
        [[1.1, 100.0], [1.7777, 2000000.0], [3.0, 500.0], [1.25, 0.0]],
        dtype=torch.float64,
    )
    grid, mask, near = actions(y)
    assert len(grid) == 514 and mask[3].all()
    for k, (t, r) in enumerate(y):
        assert torch.equal(mask[k], (grid - t).abs() * r / t <= 3)
        assert mask[k, near[k]]


def test_mass_disregards_internal_split():
    x = (
        torch.tensor([[0.2, 0.5, 0.3], [0.4, 0.3, 0.3]], dtype=torch.float64)
        .log()
        .requires_grad_()
    )
    mask = torch.tensor([[True, True, False]] * 2)
    z = interval_loss(x, mask)
    np.testing.assert_allclose(z.detach(), -np.log(0.7))
    z.backward()
    assert (x.grad[:, :2] < 0).all() and (x.grad[:, 2] > 0).all()


def drawing(a, b):
    return {
        "meta": {},
        "panels": [
            {"name": k, "verts": [[0, 0], [s, 0], [0, s]], "edges": [["line"]] * 3}
            for k, s in zip(("a", "b"), (a, b), strict=True)
        ],
        "stitches": [[["a", 0], ["b", 1], 0], [["b", 2], ["a", 1], 0]],
    }


def test_scale_and_label_blinding():
    a, b = drawing(10, 20), drawing(80, 5)
    code = [("gather", 0, 1.1), ("gather", 1, 2)]
    assert list(descriptors(a, code)) == [("a", "b")]
    np.testing.assert_array_equal(
        descriptors(a, code)["a", "b"], descriptors(b, code)["a", "b"]
    )
    net = Head(2).eval()
    grid = torch.tensor([1.1, 2.0], dtype=torch.float64)
    im = torch.zeros(1440)
    ops = [["gather", ["a", 0], ["b", 1], 1.1], ["gather", ["a", 1], ["b", 2], 2.0]]
    alt = [[*op[:3], 3.0] for op in ops]
    assert predict(a, ops, im, grid, net) == predict(b, alt, im, grid, net)
    x, y = lengths(0, 2.0)
    np.testing.assert_allclose([x * y, x / y], [10000.0, 2])


def test_preference_and_cancellation():
    from select_arc_targets import choose

    menu = [1.19, 1.2, 1.3]
    arcs = np.array([[120.0, 100.0]])
    assert choose(menu, arcs) == 1.19
    assert choose(menu, arcs, True) == 1.2
    arcs = np.array([[130.0, 100.0], [110.0, 100.0]])
    assert choose(menu, arcs.sum(0, keepdims=True)) == 1.19
    assert choose(menu, arcs) == 1.2


def test_same_correspondence_for_entire_menu():
    from grade_arc_selection import possible

    menus = [{"menus": {"interval": [1.1]}}] * 2
    requests = [
        [[{"t": v, "y": 100}] for v in values] for values in ((1.1, 2.0), (2.0, 1.1))
    ]
    assert not possible(menus, requests, "interval")
    menus[0] = {"menus": {"interval": [1.1, 2.0]}}
    assert possible(menus, requests, "interval")


def test_public_arc_counts():
    from plot_arc_targets import ROOT, figure, read

    assert (ROOT / "paper/arc_targets.svg").read_text(encoding="utf8") == figure()
    heads = {(r["subset"], r["method"]): r for r in read("archead_totals")}
    for row in read("arcpick_totals"):
        old = heads.get((row["subset"], row["method"]))
        if old:
            assert all(row[k] == old[k] for k in ("sewn", "boundary", "correct"))
    for row in read("arcpick_limits"):
        assert int(row["possible"]) >= max(int(row["selected"]), int(row["first"]))
    assert all(int(r["grid_all"]) == int(r["n"]) for r in read("archead_errors"))
    for row in read("arcfactor_direct"):
        assert int(row["passed"]) == int(row["baseline"]) + int(row["gain"]) - int(
            row["loss"]
        )
    for row in read("arcpaired_changes"):
        if (
            row["more_self_consistent_groups"] == "1"
            and row["subset"] == "nonmodal_eligible"
        ):
            assert [
                int(row[k]) for k in ("more_correct", "equal_correct", "fewer_correct")
            ] == [0, 12, 3]
    assert read("archead_gate")[0]["advance"] == "0"
