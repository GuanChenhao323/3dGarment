from itertools import combinations

import numpy as np

from experiments.structure.atomic_edges import Vocabulary
from experiments.structure.decode_atomic import Program, attach


def miniature():
    choices = [(0, 1, 2), (2, 3, 0), (0, 2, 1), (1, 3, 3)]
    c = Vocabulary(
        {
            "slots": [["p", 0, 4]],
            "bank": [[["p", "p", *v], [[1, 0.1, 4], [2, 0.2, 1]]] for v in choices],
        }
    )
    return c, {
        ("p",): [(), (1, 1, 0), (0, 0, 1, 1), (1, 1, 1, 1)],
        ("p", "p"): [(), (choices[0],), (choices[1],), tuple(choices[2:])],
    }


def brute(c, vocab, mode, x, link):
    best = -np.inf
    for n in (3, 4):
        for size in (1, 2):
            for ids in combinations(range(len(c.atoms)), size):
                ends = c.ends[list(ids)].ravel()
                if len(set(ends)) != len(ends) or max(ends) >= n:
                    continue
                mask = tuple(int(i in ends) for i in range(n))
                group = tuple(c.atoms[i][2:] for i in ids)
                if mode != "free" and mask not in vocab["p",]:
                    continue
                if mode == "bundles" and group not in vocab["p", "p"]:
                    continue
                val = (
                    sum(x[i, 1 + h] - x[i, 0] for i, h in enumerate(mask))
                    + link[list(ids)].sum()
                )
                best = max(val, best)
    return best


def test_all_three_domains():
    c, v = miniature()
    rng = np.random.default_rng(23)
    models = [Program(c, v, m) for m in ("free", "masks", "bundles")]
    for _ in range(20):
        x = rng.normal(size=(4, 3))
        z = rng.normal(size=4)
        previous = np.inf
        for model in models:
            res = model.solve(x, z)
            assert abs(res["score"] - brute(c, v, model.mode, x, z)) < 1e-7
            assert res["score"] <= previous + 1e-7
            previous = res["score"]
            action = attach(
                c, res["choice"], res["actions"], res["ids"], np.arange(8), False
            )
            assert all(o[1] == 1 for o in action["operations"])
            assert all(o[1] == 0 for o in action["mode"])
    assert models[0].solve(np.zeros((4, 3)), np.array([-2, -1, 3, -3]))["new_mask"] == 1
    assert (
        models[1].solve(np.zeros((4, 3)), np.array([3, 4, -1, -2]))["new_bundle"] == 1
    )
