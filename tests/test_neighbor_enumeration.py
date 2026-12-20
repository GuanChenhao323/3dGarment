"""Compare cyclic matching against direct enumeration with gaps and crossed edges."""

from itertools import combinations, permutations

import numpy as np

from experiments.structure.atomic_edges import Vocabulary
from experiments.structure.decode_neighbors import Prior, Problem
from experiments.structure.sewn_neighbors import histograms


def assignments():
    for p in combinations(range(5), 3):
        for q in permutations(range(5), 3):
            yield [5 * i + j for i, j in zip(p, q, strict=True)]


def test_changing_both_endpoint_orders():
    rows = list(assignments())
    bank = [
        (["a", "b", i, j, (i + j) % 2], [[0, 0.0, 1]])
        for i in range(5)
        for j in range(5)
    ]
    a = Vocabulary({"slots": [["a", 0, 5], ["b", 5, 10]], "bank": bank})
    pr = Prior(a, histograms(a, rows + rows[:24] * 5))
    g = ({"a": 5, "b": 5}, [(("a", i), ("b", i), 0) for i in range(3)])
    rng = np.random.default_rng(899)
    candidates = []
    for ids in rows:
        ends = a.ends[ids].ravel()
        for n in range(ends[::2].max() + 1, 6):
            for m in range(ends[1::2].max() - 4, 6):
                state = np.r_[np.arange(5) < n, np.arange(5) < m].astype(int)
                state[ends] = 2
                candidates.append((ids, state))
    for _ in range(3):
        x = rng.normal(size=(10, 3))
        links = rng.normal(size=25)
        problem = Problem(pr, g, x, links)
        direct = np.array(
            [
                (x[np.arange(10), s] - x[:, 0]).sum() + links[ids].sum()
                for ids, s in candidates
            ]
        )
        witness = problem.solve("base")
        for mode in ("base", "marginal", "neighbor", "permuted"):
            best = max(
                direct[i] + pr.score(mode, ids) for i, (ids, _) in enumerate(candidates)
            )
            for ref in (None, witness):
                assert abs(problem.solve(mode, ref)["score"] - best) < 1e-6
