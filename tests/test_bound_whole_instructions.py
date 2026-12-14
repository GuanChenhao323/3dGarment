"""Check whole-design certificates against exhaustive selection on tiny instances."""

import random
import sys
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip("torch")
from bound_whole_instructions import analyze, certificates, conflicts, feasible, window


def test_closed_and_directed():
    assert window("gather", 1.5, 150) == (Fraction(147, 100), Fraction(153, 100))
    assert window("ease", 0.125, 225) == (Fraction(11, 100), Fraction(14, 100))
    assert window("ease", 0.0, 1.0) == (0, Fraction(1, 2))
    assert window("gather", 1.5, 1.0)[0] == Fraction(11, 10)
    g = [{0: (1, 1, 2), 1: (1, 2, 4), 2: (1, 3, 4), 3: (2, 1, 4)}]
    adj, _, _ = conflicts(g, 4)
    assert adj == [{2, 3}, {3}, {0, 3}, {0, 1, 2}]
    assert feasible(g, [0, 1]) == [[0, 1, "2.0"]]
    with pytest.raises(ValueError):
        feasible(g, [0, 2])


def test_tight_role_and_amount_certificate():
    ds = [
        ("T", (r,), [("k", r, Fraction(z), Fraction(z + 1))])
        for r, z in [(1, 0), (1, 1), (1, 3), (2, 0)]
    ]
    results, _ = analyze(ds)
    assert [r["upper"] for r in results] == [2, 2, 3]
    assert [r["unavoidable"] for r in results] == [2, 2, 1]
    assert all(r["exact"] for r in results)


def test_brute_force():
    rng = random.Random(33)
    for _ in range(30):
        groups = [
            {
                i: (rng.randrange(2), Fraction(a), Fraction(a + 2))
                for i in range(7)
                if (a := rng.randrange(7)) != 6
            }
            for _ in range(3)
        ]
        adj, _, _ = conflicts(groups, 7)
        ids, cover = certificates(adj)
        choices = []
        for n in range(8):
            for s in combinations(range(7), n):
                try:
                    feasible(groups, s)
                except ValueError:
                    continue
                choices.append(len(s))
        assert len(ids) <= max(choices) <= len(cover)
