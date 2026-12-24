import pytest

from experiments.structure import grade_connected_correction as m


def test_keep_all_gates():
    p = dict.fromkeys(m.g.FIELDS, 100)
    c = {**p, "cut": 70, "broken": 80}
    v = {**p, "cut": 70, "broken": 75, "saved": 75, "iou": 99.5}
    index = {
        (a, k): r
        for a in m.front.ARMS
        for k, r in (("cut", c), ("projected", p), ("connected", v))
    }
    assert m.qualifies(index)
    assert ("program", "advice") not in index
    for key in ("saved", "iou", "f1", "joint"):
        assert not m.qualifies(
            {**index, ("geometry", "connected"): {**v, key: v[key] - 0.1}}
        )
    with pytest.raises(ValueError):
        m.tables([])


def test_skip_rejected():
    assert m.measure(None, None, None, None, None, None, None) is None
    with pytest.raises(ValueError):
        m.measure(None, None, None, None, None, None, {"x": 1})
