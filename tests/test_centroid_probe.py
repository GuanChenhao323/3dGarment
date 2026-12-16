import torch
from centroid_probe import aggregate, bound
from train_panel_vectors import topology


def test_bow_tie():
    xy = torch.tensor(
        [
            [0.0, 0.0],
            [4.0, 4.0],
            [0.0, 4.0],
            [4.01, 0.0],
            [0.0, 0.0],
            [4.0, 0.0],
            [4.0, 4.0],
            [0.0, 4.0],
        ],
        dtype=torch.double,
        requires_grad=True,
    )
    top = topology([4, 4], torch.empty(0, 2, dtype=torch.long), len(xy))
    a, b, flag, span = bound(
        xy, top, torch.zeros(8, dtype=torch.long), xy.new_zeros(8, 4)
    )
    assert flag.tolist() == [True, False]
    assert a[0].abs().max() > 50
    assert b[0].abs().max() <= span[0]
    assert torch.equal(a[1], b[1])
    b[0].square().sum().backward()
    assert torch.isfinite(xy.grad).all()
    assert xy.grad[4:].count_nonzero() == 0


def test_decision_counts_all_batches():
    rows = []
    for cos in (1.0, -0.2, 0.5, 0.1):
        s = {
            "outside": int(cos != 1),
            "panels": 5,
            "diagonal_um": 500,
            "outside_um": 40,
            "cosine": cos,
            "unguarded_norm": 2.0,
            "guarded_norm": 0.1,
            "peak_um": 100,
            "guarded_um": 90,
            "span_um": 50,
        }
        rows.append({"values": {"shape": s, "graph": s}})
    for r in aggregate(rows):
        assert (r["n"], r["panels"], r["outside"]) == (4, 20, 3)
        assert (r["affected"], r["discordant"], r["opposing"]) == (3, 2, 1)
