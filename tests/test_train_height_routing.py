import torch

from experiments.structure import train_height_routing as m


def test_rotation_and_closing_edge():
    def panel(name, dy, r):
        return {
            "name": name,
            "place": [0, dy, 0, 0, 0, r],
            "verts": [[0, 0], [12, 0], [0, 18]],
            "edges": [0, 1, 2],
        }

    p = m.heights(
        {
            "panels": [panel("b", 200, 90), panel("a", 100, 0)],
            "stitches": [[["b", 0], ["a", 2], 0], [["a", 0], ["a", 1], 0]],
        }
    )
    assert p == {("b",): 204, ("a",): 106, ("a", "b"): 157.5, ("a", "a"): 104.5}


def test_routing_isolation():
    torch.manual_seed(1212)
    x = torch.randn(3, m.reg.DIM * 4 + m.reg.D)
    z = x.clone()
    z[:, -120:] = 0
    for arm in m.ARMS:
        f = m.network([2, 3], [0, 3], arm).net.eval()
        a = f(x, x) - f(x, z)
        assert (a != 0).any(dim=0).tolist() == [arm != "height"] * 2 + [
            arm != "reverse"
        ] * 3
        assert torch.equal(f(x), f(x, x))
