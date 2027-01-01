import torch

from experiments.structure import fit_count_prefix as f


def test_refinements_and_self_stitches():
    keys = [("a",), ("a", "a"), ("a", "b")]
    vocab = [[[], [1]], [[], [0]], [[], [1, 2]]]
    bank = [[], [], [], [([2], [], 2)], [], [([1, 5], [], 1), ([3, 4], [], 1)]]
    assert f.contributions(keys, vocab, bank).tolist() == [
        [0] * 5,
        [1, 0, 0, 0, 0],
        [0] * 5,
        [0, 1, 0, 1, 0],
        [0] * 5,
        [0, 2, 1, 1, 1],
        [0, 2, 1, 0, 2],
    ]


def test_marginal_and_full_ranks():
    codes = torch.tensor(
        [
            [1, 2, 1, 0, 0],
            [1, 2, 1, 0, 1],
            [2, 2, 1, 0, 0],
            [3, 2, 1, 0, 0],
            [4, 2, 1, 0, 0],
        ]
    )
    r = f.choices(torch.log(torch.tensor([[0.2, 0.2, 0.3, 0.15, 0.15]])), codes)
    assert r["expanded"].tolist() == [[0, 2, 3, 4]]
    assert r["five"].tolist() == [[2, 0, 1, 3]]


def test_hidden_counts_cannot_leak():
    c = torch.tensor([[2, 4, 1, 1, 3], [2, 4, 1, 2, 0], [3, 3, 1, 0, 0]])
    m = f.Generator([2, 3], [1, 2], c).eval()
    x = torch.randn(1, 4 * f.reg.DIM + f.reg.D).expand(3, -1)
    with torch.no_grad():
        h = m.image(x)
        v = [m.layout(x, h, c, torch.full((3,), n)) for n in (0, 3, 5)]
        assert torch.allclose(v[0][0], v[0][2], atol=1e-6)
        assert torch.allclose(v[1][0], v[1][1], atol=1e-6)
        assert not torch.allclose(v[2][0], v[2][1])
