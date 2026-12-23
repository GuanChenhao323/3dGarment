import numpy as np
from screen_panel_edits import resize

from experiments.structure import envelope_projection as solver
from tests.test_pinned_resize import example


def test_ordinary_equal():
    p, ops = example()
    q = resize(p, "a", 0, 1)
    rules = solver.rules(p)
    assert rules["equal"] == ops["equal"] and rules["loose"] == ops["loose"]
    bands = solver.envelope(p)
    x = solver.solve(p, q, "a", bands)
    assert not any(solver.violations(x, bands))
    assert np.array_equal(q.panels["a"].vertices, x.panels["a"].vertices)
    assert 6.99 <= np.abs(x.panels["b"].vertices - p.panels["b"].vertices).sum() <= 7.02


def test_multiple_slopes():
    p, _ = example()
    p.panels["a"].vertices[1, 0] = 240
    p.panels["a"].sync_edges()
    assert solver.rules(p)["band"][0][0][0] == "ease"
    bands = solver.envelope(p)
    assert len(bands[0]) >= 3
    assert not any(solver.violations(p, bands))
    q = resize(p, "a", 0, -1)
    x = solver.solve(p, q, "a", bands)
    assert not any(solver.violations(x, bands))
    assert np.array_equal(q.panels["a"].vertices, x.panels["a"].vertices)
    assert (
        np.abs(x.panels["b"].vertices - p.panels["b"].vertices).sum(axis=1).max()
        <= 10.00001
    )
    p.panels["a"].vertices[1, 0] = 320
    p.panels["a"].sync_edges()
    assert solver.rules(p)["band"][0][0][0] == "gather"
