import pytest

from experiments.structure import grade_protect_raw as m


def test_protection_gate():
    p = dict.fromkeys(m.FIELDS, 100)
    a = {**p, "broken": 85, "saved": 90}
    ctrl = {k: p.copy() for k in m.src.READERS}
    v = {"emitted": a, "procedure": p}
    assert m.passes(v, ctrl, 0)
    assert not m.passes(v, ctrl, 1)
    for k in ("t2", "directed", "saved", "broken", "cut"):
        assert not m.passes(
            {**v, "emitted": {**a, k: a[k] + (1 if k in ("broken", "cut") else -1)}},
            ctrl,
            0,
        )
    assert not m.passes({**v, "procedure": {**p, "cut": 101}}, ctrl, 0)


def test_missing_grade():
    with pytest.raises(ValueError):
        m.assess(None, {}, {"x": 1}, None, {}, None, None)
    assert m.assess(None, None, None, None, {"invalid": "bad"}, None, None) is None
    with pytest.raises(ValueError):
        m.tables([])
