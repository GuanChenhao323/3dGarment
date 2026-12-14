"""Enumerate every two-panel solution, including self-seams and tight live limits."""

import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip("torch")
from balance_panel_quotas import balance, status


@pytest.mark.parametrize("limit", [0, 1, 6])
def test_optimum(limit):
    rng = np.random.default_rng(123 + limit)
    fields = [p for p in product(range(4), repeat=3) if sum(p) >= 3]
    feasible = [
        (u, v)
        for u, v in product(fields, repeat=2)
        if 0 <= u[0] - u[1] <= limit and u[0] + v[0] == u[1] + v[1]
    ]
    for _ in range(8):
        scores = rng.normal(size=(2, 3, 4))

        def score(p, scores=scores):
            return sum(
                scores[i, j, n] for i, x in enumerate(p) for j, n in enumerate(x)
            )

        path, val = balance(scores, limit)
        assert tuple(map(tuple, path)) in feasible
        assert val == pytest.approx(max(map(score, feasible)))
        assert val == pytest.approx(score(path))


def test_failures():
    assert status([[0, 1, 3], [1, 0, 2]]) == "prefix"
    assert status([[1, 1, 1]]) == "ok"
    assert status([[1, 1, 0]]) == "short"
    assert status([[1, 1, 48]] * 7) == "length"
    assert status([[0, 0, 3]]) == "empty"
    assert status([[1, 0, 2]]) == "unclosed"
    assert status([[48, 0, 0]] * 3) == "prefix"
    with pytest.raises(ValueError):
        balance(np.full((2, 3, 4), np.nan))


def test_proposals_decode_over_bins():
    import torch
    from decode_parallel_quotas import propose

    class Model:
        def fields(self, x, n):
            plan = torch.tensor([[[2, 0, 1], [0, 2, 1]]])
            return torch.nn.functional.one_hot(plan, 49).float()

    a, b = propose(Model(), torch.zeros(64), 2)
    assert a == b == [[2, 0, 1], [0, 2, 1]]
