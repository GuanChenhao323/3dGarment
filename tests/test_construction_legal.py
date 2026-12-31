import numpy as np

from experiments.structure import predict_construction_mixture as pred


def test_legal_against_unpruned_assignment():
    keys = [("a",), ("b",), ("a", "b")]
    mask = [(), (0, 0, 1), (1, 0, 0)]
    vocab = [mask, mask, [(), ((2, 2, 2),), ((0, 0, 2),)]]
    bank = [[] for _ in range(7)] + [[([0], [0.0], 3)], [([0], [0.0], 4)]]
    search = pred.dec.Search(keys, vocab)
    for step in (0.0, 10.0, 90.0):
        z = np.array([-50.0, 0.0, -8.0, -50.0, -2.0, 0.0, -50.0, -step, -0.1])
        r = pred.legal(search, z, z, bank, True)
        assert r["mismatch"] == 0 and len(r["stitches"]) == 1
        assert r["picks"] == ([1, 1, 1] if step == 0 else [2, 2, 2])
        assert r["score"] == (-2.0 if step == 0 else -8.1)
