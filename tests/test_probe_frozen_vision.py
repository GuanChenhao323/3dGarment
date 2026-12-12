import numpy as np
import probe_frozen_vision as p
import pytest


def test_training_only_centering_and_fusion():
    x = np.random.default_rng(12).normal(size=(14, 5))
    a = {k: x for k in p.MODES[:3]}
    b = {k: x[[8, 4]] for k in a}
    out = p.rank(a, b)
    assert all(ids[0][0] == 8 and ids[1][0] == 4 for ids in out.values())
    assert p.similarity(x, x[[8]])[0, 8] == pytest.approx(1)
    with pytest.raises(ValueError):
        p.similarity(np.zeros_like(x), x)


def test_recall_and_shift(monkeypatch):
    monkeypatch.setattr(p, "interval", lambda x: [(0, 0, 0)] * x.shape[1])
    xs = [(i, (i,), i) for i in range(8)]
    rankings = {k: [list(range(8)), list(reversed(range(8)))] for k in p.MODES}
    rows, summary, comp = p.report(xs, [xs[0], xs[7]], rankings)
    assert rows[0]["cells"] == [1] * 6 and rows[0]["shift_cells"] == [0, 0, 0, 1, 1, 1]
    assert len(summary) == 8 and len(comp) == 48 and summary[0]["supported_exact"] == 2
    with pytest.raises(ValueError):
        p.hits(xs, xs[0], [0] * 8)
