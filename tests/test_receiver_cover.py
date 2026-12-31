from itertools import combinations

import numpy as np
import pytest

from experiments.structure import receiver_cover as model


def test_certificates_are_optimal():
    rng = np.random.default_rng(88)
    for n in range(1, 9):
        for _ in range(25):
            x = np.sort(rng.random(n))
            costs = np.ceil(
                np.abs(x[:, None] - x[None, :]) * rng.integers(1, 50, size=(n, 1))
            ).astype(int)
            med = int(rng.integers(n))
            tol = int(rng.integers(10))
            ids, proof = model.grid(costs, med, tol)
            model.verify(costs, med, tol, ids, proof)
            feasible = [
                (len(z), int(costs[:, z].min(axis=1).max()))
                for k in range(1, n + 1)
                for z in combinations(range(n), k)
                if med in z
            ]
            assert len(ids) == min(k for k, t in feasible if t <= tol)
            budget = int(rng.integers(1, n + 1))
            assert model.solve([(x[:, None], costs, med)], budget)[0] == min(
                t for k, t in feasible if k <= budget
            )


def test_minimax_allocates_to_longer_receiver():
    problems = []
    for L in (100.0, 700.0):
        pairs = [((np.log(v),), (L,)) for v in (1.2, 1.3, 1.4)]
        problems.append(model.problem((5,), pairs[1][0], pairs))
    (_, b, m), _, z = model.build(problems, 4)
    assert list(map(len, b)) == [1, 3] == list(map(len, m))
    assert z["minimum_entries"] <= 4 < z["tighter_entries"]
    assert model.describe(problems, b)["worst_um"] == z["tolerance_um"]


def test_reject_noninterval():
    with pytest.raises(ValueError, match="Noninterval"):
        model.grid(np.array([[1, 10, 1]]), 1, 2)
