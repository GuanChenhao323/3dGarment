from types import SimpleNamespace

import numpy as np
import pytest

from experiments.structure import local_identity as s


def test_tie_and_orientation(monkeypatch):
    p = SimpleNamespace(panels=["left", "right"])
    monkeypatch.setattr(s.near, "cost", lambda *_: np.array([[3.0, 2.0], [1.0, 1.0]]))
    assert s.alerts(p, p) == ["left"]


def test_forbid_one_panel_mask_at_a_time():
    x, y, z = ("a", 1), ("a", 3), ("b", 4)
    cost = {x: 1.0, y: 2.0, z: 0.5}
    forbid = s.exclusions(cost, set(), ["a"])
    assert s.proj.minimum(cost, forbid) == {x}
    forbid += s.exclusions(cost, {x, z}, ["a"])
    assert s.proj.minimum(cost, forbid) == {y}
    with pytest.raises(ValueError):
        s.exclusions(cost, {x, y}, ["a"])


def test_shared_join_can_force_rollback_on_another_panel():
    x, y = ("a", 0), ("b", 0)
    cost = {x: 1.0, y: 3.0}
    forbid = s.exclusions(cost, set(), ["a"]) + [{x: 1, y: 0}]
    assert s.proj.minimum(cost, forbid) == {x, y}
