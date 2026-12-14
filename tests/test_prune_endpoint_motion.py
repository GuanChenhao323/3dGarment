import numpy as np
import pytest
from prune_endpoint_motion import retract
from shared_endpoint_bound import worst

from tests.test_shared_endpoint_bound import chain


def test_retract_removes_unused_motion_and_keeps_threshold():
    p, ops = chain(85)
    q = p.copy()
    for name, i, dy in (("a", 0, 10), ("a", 2, -10), ("b", 1, 6), ("c", 1, 6)):
        q.panels[name].vertices[i, 1] += dy
        q.panels[name].sync_edges()
    q.panels["b"].vertices[:, 0] += 5
    q.panels["b"].sync_edges()
    with pytest.raises(ValueError):
        retract(p, p, ops)
    r = retract(p, q, ops)
    assert worst(r, ops) <= 3
    assert worst(q, ops) == pytest.approx(1)
    for k, v in p.panels.items():
        before = np.abs(q.panels[k].vertices - v.vertices).sum(1)
        after = np.abs(r.panels[k].vertices - v.vertices).sum(1)
        assert np.all(after <= before + 1e-7)
    assert np.abs(r.panels["a"].vertices - p.panels["a"].vertices).sum() < 19
