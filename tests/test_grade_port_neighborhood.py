import pytest

from experiments.structure import grade_port_neighborhood as s


def test_miss_beats_old_then_loses_and_tie():
    hits = [0, 1, 0]
    a = s.contrast(2, 0, 0, hits, [3, 5, 8])
    assert a["better"] == a["better_missed"] == 1 and not a["gain"]
    b = s.contrast(0, 0, 0, hits, [3, 3, 0])
    assert b["equal"] and not b["better"]
    with pytest.raises(ValueError):
        s.contrast(0, 0, 0, hits, [2, 4, 1])


def test_full_gate():
    v = {"old": 317, "graph": 317, "old_contour": 185, "contour": 185}
    u = {"old": 4, "graph": 6}
    assert s.gate(v, u, {"graph": 5})
    assert not s.gate(v, u, {"graph": 6})
    assert not s.gate({**v, "contour": 184}, u, {"graph": 0})
