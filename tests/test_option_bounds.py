import itertools
from pathlib import Path

import numpy as np
import pytest


def test_envelopes_against_all_vertices(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    pytest.importorskip("torch")
    from experiments.structure.option_bounds import envelopes

    g = np.array([0, 0, 0, 1, 1])
    host = np.array([1, 3])
    w = np.array([0.2, -0.6, -0.1, 0.3, 0.4])
    bounds = envelopes(g, host, w)
    for k, bonus in bounds.items():
        points = np.array(list(itertools.product([0, 1], repeat=len(g))))
        terms = points * w if k == "selective" else (2 * points - 1) * np.log(2)
        for a in range(3):
            for b in range(3, 5):
                best = (terms[:, [a, b]].sum(1) - terms[:, host].sum(1)).max()
                assert abs(bonus[[a, b]].sum() - best) < 1e-9
    with pytest.raises(ValueError):
        envelopes(g, host, 2 * w)
