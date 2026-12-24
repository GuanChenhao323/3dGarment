import torch

from experiments.structure.support_coverage import coverage


def test_swap_compares_two_assignments():
    h = torch.tensor([[0.0], [1.0], [3.0]])
    a = torch.diag(torch.arange(3))
    for x, w, s, t in ((h, 1, 0, 0), (h.flip(0), 0, 1, 0), (h * 0, 0, 0, 1)):
        r = coverage(x, h, a, [1, 0, 2])
        assert r["links"] == r["graph_changed"] == r["all_one"] == 1
        assert (r["witness"], r["swap"], r["tie"]) == (w, s, t)


def test_long_cycle_and_wider_neighborhood():
    h = torch.arange(3.0).reshape(-1, 1)
    a = torch.diag(torch.arange(3))
    r = coverage(h, h, a, [2, 0, 1])
    assert (r["links"], r["one"], r["three"], r["all_one"], r["all_three"]) == (
        3,
        2,
        3,
        0,
        1,
    )


def test_ineligible_disagreements():
    a = torch.diag(torch.tensor([1, 1, 2, 3]))
    h = torch.tensor([[0.0], [1.0], [2.0], [2.0]])
    r = coverage(h, h, a, [1, 0, 3, 2])
    assert r["symmetric"] == r["identical"] == 1
    assert not r["eligible_links"] and not r["any_three"]
    assert not coverage(h, h, a, [0, 1, 2, 3])["all_one"]


def test_simultaneous_swap_can_be_an_automorphism():
    h = torch.arange(4.0).reshape(-1, 1)
    a = torch.eye(4, dtype=torch.long).roll(2, dims=0)
    r = coverage(h, h, a, [1, 0, 3, 2])
    assert not r["graph_changed"] and r["eligible_links"] == 2
