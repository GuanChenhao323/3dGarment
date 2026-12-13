import numpy as np
from audit_connected_access import masks
from score_anonymous_beam import shape
from screen_connected_panels import rank_pairs, screen
from stitch_topology import contour_key
from swap_connected_panels import library, serialize, substitute


def test_factorization():
    e = [((0, 0), (1, 0), 1), ((1, 1), (2, 1), 1)]
    ts = [serialize(s, e) for s in ([4, 4, 4], [4, 5, 6], [6, 5, 4])]
    vocab = {}

    def encode(t):
        return [vocab.setdefault(m, len(vocab)) for m in masks(shape(t)).values()]

    words = list(map(encode, ts))
    pred = np.array([0.2 + 0.1 * i for i in range(len(vocab))])
    db = {i: library(t) for i, t in enumerate(ts)}
    ids = list(db)
    args = ids, [1, 0.5, 0.25], db, words, pred
    parts, edges, base, order = rank_pairs(*args)
    assert sorted(base) == sorted(order)
    last = -np.inf
    for k in order:
        x, y = (parts[a[k]][1] for a in edges)
        swap = substitute(x, y)
        if swap is not None:
            v = np.bincount(encode(serialize(*swap)), minlength=len(vocab))
            cost = np.sum((v - pred) ** 2)
            assert cost >= last - 1e-8
            last = cost
    known = {contour_key(*shape(t)) for t in ts}
    r = screen(*args, known, cap=2)
    for m in ("novel", "mask"):
        graphs = {contour_key(*shape(x["actions"])) for x in r[m]["beam"]}
        assert len(graphs) == 2 and not graphs & known
    assert screen([0], [1], {0: db[0]}, words, pred, known)["pairs"] == 0
