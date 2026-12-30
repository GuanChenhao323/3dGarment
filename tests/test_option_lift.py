from pathlib import Path

import numpy as np
import pytest


def test_menu(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    pytest.importorskip("torch")
    from experiments.structure import predict_option_lift as v

    s = v.dec.Search([("a",), ("a", "a")], [[(), (1, 1, 0)], [(), ((0, 1, 0),)]])
    host = np.array([0, 2])
    rows = np.array([[1, 2], [0, 3]])
    assert v.mixing(host, host, rows) == 0
    assert v.mixing(rows[0], host, rows) == 1
    assert v.mixing(np.array([1, 3]), host, rows) == 2
    with pytest.raises(ValueError):
        v.mixing(np.array([1, 3]), host, rows[:1])
    assert v.menu(s, host, rows[:1]).tolist() == [True, True, True, False]
    p = v.frequencies(s, rows)
    assert np.allclose(p, 0.5) and np.allclose(v.evidence(s, p, rows), 0)
    q = v.frequencies(s, np.repeat(rows[:1], 100, axis=0))
    assert np.allclose(v.evidence(s, q, rows[1:]), np.log([2, 0.5, 0.5, 2]))
