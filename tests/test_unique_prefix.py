import torch
from predict_unique_prefix import prune
from probe_opening_bits import canonical


def test_selection_and_history():
    y = torch.tensor(
        [
            [0.0, -1, -2, -3, -4, -7, -5, -6, -8, -9],
            [0.0, -1, -2, -3, -4, -5, -5, -5, -5, -9],
        ]
    )
    old = y.clone()
    prune(y)
    assert y[0].isfinite().nonzero().flatten().tolist() == [0, 1, 2, 3, 4, 6, 7, 9]
    assert y[1].isfinite().nonzero().flatten().tolist() == [0, 1, 2, 3, 4, 5, 6, 9]
    assert torch.equal(y[y.isfinite()], old[y.isfinite()])


def test_matches_full_grouping():
    torch.manual_seed(8)
    parents = [[5, 6, 9], [6, 5, 9], [8, 7, 4]]
    y = torch.randn(3, 12)
    best = {}
    for i, p in enumerate(parents):
        for j in range(4, 12):
            k = tuple(canonical(p + [j]))
            best[k] = max(best.get(k, -torch.inf), float(y[i, j]))
    prune(y)
    keep = [
        (tuple(canonical(p + [j])), float(y[i, j]))
        for i, p in enumerate(parents)
        for j in range(4, 12)
        if y[i, j].isfinite()
    ]
    assert len(keep) == len(best) and dict(keep) == best
