from itertools import combinations

import numpy as np

from experiments.structure.atomic_edges import Vocabulary
from experiments.structure.decode_neighbors import Prior, Problem
from experiments.structure.sewn_neighbors import histograms


def sample():
    atoms = [
        ["p", "p", 0, 2, 1],
        ["p", "p", 1, 3, 1],
        ["p", "q", 1, 2, 0],
        ["p", "q", 0, 0, 0],
        ["p", "q", 3, 1, 1],
    ]
    a = Vocabulary(
        {
            "slots": [["p", 0, 4], ["q", 4, 7]],
            "bank": [[t, [[0, 0.0, 1]]] for t in atoms],
        }
    )
    pr = Prior(a, histograms(a, [[0, 2], [1, 3], [0, 4], [0, 4], [3, 4]]))
    graph = ({"p": 3, "q": 3}, [(("p", 0), ("p", 2), 1), (("p", 1), ("q", 2), 0)])
    return a, pr, graph


def test_all_cyclic_optima():
    a, pr, graph = sample()
    rng = np.random.default_rng(125)
    for _ in range(8):
        x = rng.normal(size=(7, 3))
        links = rng.normal(size=5)
        p = Problem(pr, graph, x, links)
        for mode in ("base", "marginal", "neighbor", "permuted"):
            vals = []
            for i, j in combinations(range(5), 2):
                if not i < 2 <= j:
                    continue
                ends = a.ends[[i, j]].ravel()
                if len(set(ends)) != 4:
                    continue
                for n in (3, 4):
                    if n == 3 and 3 in ends:
                        continue
                    state = np.ones(7, int)
                    if n == 3:
                        state[3] = 0
                    state[ends] = 2
                    vals.append(
                        (x[np.arange(7), state] - x[:, 0]).sum()
                        + links[i]
                        + links[j]
                        + pr.score(mode, [i, j])
                    )
            assert abs(p.solve(mode)["score"] - max(vals)) < 1e-6
            if mode in pr.extra:
                assert abs(p.solve(mode, p.solve("base"))["score"] - max(vals)) < 1e-6
        fixed = Problem(pr, graph, x, links, True)
        assert fixed.solve("neighbor")["ids"] == [0, 2]
