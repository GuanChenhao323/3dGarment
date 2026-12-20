import itertools

import numpy as np

from experiments.structure.atomic_edges import Vocabulary
from experiments.structure.decode_join_counts import Program
from experiments.structure.join_counts import Contact


def tiny():
    a = Vocabulary(
        {
            "slots": [["p", 0, 3], ["q", 3, 6]],
            "bank": [
                [t, [[0, 0.0, 1]]]
                for t in [
                    ["p", "q", 0, 0, 0],
                    ["p", "q", 1, 1, 0],
                    ["p", "q", 0, 1, 0],
                    ["p", "p", 1, 2, 1],
                ]
            ],
        }
    )
    c = Contact([[["p", "q"], [1, 2], [1, 2]], [["p", "p"], [1], [1]]])
    return Program(a, c, {k: [] for k in [("p",), ("q",), *c.keys]})


def test_partition_counts_all_distinct_sets():
    p = tiny()
    z = p.normalizers(np.log([[2.0, 3.0, 5.0, 7.0]]))
    np.testing.assert_allclose(np.exp(z), [[10.0, 31.0, 7.0]])
    assert p.modes(np.array([[0.0, 3.0, 2.0], [0.0, -1.0, 2.0]])).tolist() == [
        [2, 1],
        [1, 1],
    ]


def test_against_exhaustive_search():
    p = tiny()
    rng = np.random.default_rng(131)
    pruned = 0
    for _ in range(24):
        x = rng.normal(size=(6, 3))
        links = rng.normal(size=4)
        bonus = rng.normal(size=3) * 3
        g = x[:, 1] - x[:, 0]
        w = links + (x[:, 2] - x[:, 1])[p.a.ends].sum(1)
        vals = []
        for n in range(1, 4):
            for ts in itertools.combinations(range(4), n):
                ids = list(ts)
                ep = p.a.ends[ids].ravel()
                if len(set(ep)) != len(ep):
                    continue
                k = np.bincount(p.pair[ids], minlength=2)
                for m in (3, 6):
                    if max(ep) < m:
                        val = g[:m].sum() + w[ids].sum()
                        b = bonus[k[p.groups] == p.k].sum()
                        vals.append((val + b, val, ids))
        best, val, ids = max(vals)
        witness = {"score": val, "ids": ids}
        pruned += int(not p.subset(g, w, bonus, witness).all())
        for ref in ({}, witness):
            actual = p.solve(x, links, bonus, ref)
            assert abs(actual["score"] - best) < 1e-6
    assert pruned > 0
