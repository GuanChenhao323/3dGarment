import torch

from experiments.structure.train_chord_frame import components, create, penalties, same


def test_component_sign_scale_and_floor():
    u = torch.tensor([[0.0, 40.0], [0.0, -40.0], [2.0, 0.0], [0.0, 0.0]])
    v = torch.tensor([[2.0, 44.0], [2.0, -44.0], [4.0, 2.0], [2.0, 2.0]])
    want = torch.tensor([[0.1, -0.05], [0.1, 0.05], [0.1, 0.1], [0.1, 0.1]])
    torch.testing.assert_close(components(v, u), want)
    torch.testing.assert_close(components(3 * v[:2], 3 * u[:2]), want[:2])


def test_closed_edges_translation_rotation_and_gradient():
    y = torch.tensor([[0.0, 0.0], [36.0, 2.0], [1.0, 40.0]])
    x = (y + torch.tensor([[1.0, 1.0], [2.0, 0.1], [-2.0, -1.0]])).requires_grad_()
    nxt = torch.tensor([1, 2, 0])
    a = penalties(x, (y / 120).asinh(), nxt)
    rot = torch.tensor([[0.0, 1.0], [-1.0, 0.0]])
    b = penalties(x @ rot + 40, ((y @ rot) / 120).asinh(), nxt)
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(a["frame"], (a["axial"] + a["cross"]) / 2)
    a["frame"].backward()
    assert torch.isfinite(x.grad).all() and x.grad.norm() > 0


def test_matched_start():
    assert same(create(2)[0].state_dict(), create(2)[0].state_dict())
