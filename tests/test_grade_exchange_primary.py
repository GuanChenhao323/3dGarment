import pytest

from experiments.structure import grade_exchange_primary as m


def test_gate():
    b = dict.fromkeys(m.g.FIELDS, 10)
    a = {**b, "joint": 15, "f1": 9, "iou": 9}
    assert m.prefer(a, b) and not m.prefer(b, a)
    for k in ("joint", "f1", "iou", "saved", "directed", "t2", "verified"):
        assert not m.prefer({**a, k: a[k] - 1}, b)
    assert not m.prefer({**a, "broken": 11}, b)


def test_controls():
    t = {
        "repair": 2,
        "harm": 1,
        "matched": 8,
        "over": 3,
        "t2": 0,
        "own": 0,
        "verified": 0,
        "joint": 0,
        "t1_fail": 0,
        "iou_ppm": 400000,
        "f1_ppm": 500000,
    }
    d = {
        "repair": 2,
        "harm": 1,
        "matched": 8,
        "end": 3,
        "fixed": 2,
        "broken": 0,
        "net": 2,
        "saved": 7,
    }
    assert m.vector(t, d)[6:] == [1, 1, 0.4, 0.5, 2, 0, 2, 7]
    with pytest.raises(ValueError):
        m.vector(t, {**d, "end": 2})
    with pytest.raises(ValueError):
        m.tables([])
