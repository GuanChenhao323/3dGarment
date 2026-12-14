import torch
from draw_amount_quantiles import LISTS, menus, permutation, select
from grade_amount_quantiles import best, summarize, transitions
from train_signed_feed import K, decode


def test_exact_marginals():
    logits = torch.tensor([[0, 0, 4], [0, 4, 0], [4, 0, 0]] * 3)
    bins = torch.zeros(9, 2, K)
    bins[0, 0, 0] = 100
    out = logits, bins
    codes = decode(out)[0]
    r = menus(out, codes, 325)
    assert r["learned"] == codes
    assert r == menus(out, codes, 325)
    assert permutation(325, 1) != permutation(325, 2)
    assert r["aligned1"] != r["shuffled1"]
    for j, c in enumerate(codes):
        if c:
            a, b = [[r[m][j] for m in names] for names in LISTS.values()]
            assert sorted(a) == sorted(b)
            assert len({t[2] for t in a}) == 5
            assert all(t[:2] == c[:2] for t in a)
            assert a[1][2] < a[2][2] < c[2] < a[3][2] < a[4][2]
        else:
            assert all(v[j] == 0 for v in r.values())


def test_geometry_selection():
    rules = {k: [["gather", 1, 2.0], 0] for seq in LISTS.values() for k in seq}
    assert set(select(rules, [[100, 180], [10, 2]])[0].values()) == {"learned"}
    rules["aligned3"] = [["gather", 1, 1.8], 0]
    picks, costs = select(rules, [[100, 180], [10, 2]])
    assert picks == {"aligned": "aligned3", "shuffled": "learned"}
    assert costs["aligned3"] == 0 and costs["learned"] == 10


def test_seam_winners_are_not_a_garment():
    assert best([[1, 0], [0, 1]]) == (1, 2, 0, 1)
    assert best([[], []]) == (0, 0, 0, 0)
    assert summarize([[[1, 0], [0, 1]], [[1], [1]], [[], []]]) == {
        "whole": 2,
        "local": 3,
        "whole_complete": 1,
        "local_complete": 2,
    }


def test_distinct_loss_and_gain():
    row = {
        "role": [1, 1, 0],
        "request": [1, 0, 0],
        "closed": [0, 1, 0],
        "projected": [0, 1, 1],
    }
    t = transitions([{"stages": {"learned": row}}], "learned")
    assert t["closed_gain"] == t["closed_loss"] == 1
    assert t["projected_gain"] == 1 and t["projected_loss"] == 0
