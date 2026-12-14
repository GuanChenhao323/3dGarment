"""Validate exact selection and reject forged proofs on small conflict graphs."""

import random
import sys
from itertools import combinations
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip("torch")
from certify_instruction_capacity import select, verify


def test_graph_certificates():
    rng = random.Random(1212)
    for n in range(1, 11):
        for p in (0, 0.2, 0.5, 0.8, 1):
            adj = [set() for _ in range(n)]
            for i, j in combinations(range(n), 2):
                if rng.random() < p:
                    adj[i].add(j)
                    adj[j].add(i)
            ids, proof = select(adj)
            verify(adj, ids, proof)
            best = max(
                k
                for k in range(n + 1)
                if any(
                    all(j not in adj[i] for i, j in combinations(g, 2))
                    for g in combinations(range(n), k)
                )
            )
            assert len(ids) == best
            with pytest.raises(ValueError):
                verify(adj, ids[:-1], proof)


def test_wrong_upper_bounds():
    adj = [{1, 2}, {0}, {0}]
    with pytest.raises(ValueError, match="clique"):
        verify(adj, [0], {"7": ["take", [0]]})
    with pytest.raises(ValueError, match="separate"):
        verify(adj, [0], {"7": ["split", [0]]})
    with pytest.raises(ValueError, match="witness"):
        verify(adj, [0, 1], {})


def test_preserving_one_design_can_preclude_maximum():
    from locate_address_losses import preserve

    # Satisfying the center prevents recovering the two mutually compatible leaves.
    adj = [{1, 2}, {0}, {0}, set()]
    assert preserve(adj, [0])[0] == [0, 3]
    assert preserve(adj, [1])[0] == [1, 2, 3]
    with pytest.raises(ValueError):
        preserve(adj, [0, 2])
