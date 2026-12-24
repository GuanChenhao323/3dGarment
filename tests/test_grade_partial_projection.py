import pytest

from experiments.structure import grade_partial_projection as m


def test_gate_requires_both_arms():
    b = {
        "net": 192,
        "f1_total": 0,
        "iou_total": 500000,
        "verified": 76,
        "joint": 64,
        "own": 156,
        "t2": 108,
        "cut": 38,
    }
    a = {**b, "net": 148, "f1_total": 1500000, "iou_total": 0, "cut": 37}
    assert m.decide(a, b, b, b)
    for k in ("net", "iou_total", "f1_total", "verified", "joint", "own", "t2"):
        assert not m.decide({**a, k: a[k] - 1}, b, b, b)
    assert not m.decide({**a, "cut": 38}, b, b, b)
    assert not m.decide(a, b, {**b, "net": 61}, b)
    assert not m.decide(a, b, {**b, "joint": 63}, b)


def test_rejections_and_denominator():
    with pytest.raises(ValueError):
        m.tables([])
    z = m.tables(
        [{"rank": i, "geometry": None, "program": None} for i in range(1, 501)]
    )
    assert all(
        x["rejected"] == 500 and x["net"] == 0 and x["n"] == 500
        for x in z["partial_scores.csv"]
    )
    assert len(z["partial_pairs.csv"]) == 80 and not any(
        x["pass"] for x in z["partial_gate.csv"]
    )


def test_measure():
    x = dict.fromkeys(m.FIELDS, 0)
    assert m.measures(x, 1, 3)["net"] == -2
