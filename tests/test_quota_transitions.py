"""Compare the two restricted decoders against exhaustive small graphs."""

import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip("torch")
from quota_transitions import Inventory, steps
from train_panel_counts import CAP

A = (1, 0, 2)
B = (0, 1, 2)
C = (2, 0, 1)
D = (0, 2, 1)


@pytest.mark.parametrize("interface", [False, True])
def test_recombination(interface):
    inv = Inventory([(A, B), (C, D)], limit=2)
    rng = np.random.default_rng(1212)
    for n in range(1, 6):
        scores = rng.normal(size=(n, 3, CAP + 1))
        options = []
        for plan in product(sorted(inv.triples), repeat=n):
            if sum(a - b for a, b, _ in plan) != 0:
                continue
            if any(
                not 0 <= i <= 2 or (interface and (i, t) not in inv.observed)
                for i, t in steps(plan)
            ):
                continue
            value = sum(
                scores[i, j, c] for i, t in enumerate(plan) for j, c in enumerate(t)
            )
            options.append((value, plan))
        path, score = inv.best(scores, interface)
        if not options:
            assert (path, score) == ([], None)
        else:
            y, p = max(options)
            assert score == pytest.approx(y)
            assert path == list(map(list, p))


def test_interface_can_cross_garments_but_not_invent_an_entry_count():
    inv = Inventory([(A, B), (C, D)])
    scores = np.zeros((3, 3, CAP + 1))
    p, _ = inv.best(scores, False)
    assert len(p) == 3
    assert inv.best(scores, True) == ([], None)
    desired = [A, B, C, D]
    scores = np.zeros((4, 3, CAP + 1))
    for i, t in enumerate(desired):
        scores[i, np.arange(3), t] = 1
    assert inv.best(scores, True) == (list(map(list, desired)), 12)
    with pytest.raises(ValueError):
        inv.best(scores * np.nan, False)
