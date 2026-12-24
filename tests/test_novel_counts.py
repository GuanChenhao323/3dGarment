import pytest

from experiments.structure.audit_novel_counts import audit, gap, tables


def test_tolerance():
    assert gap(2, 1.999999) == 0
    assert gap(1, 1.2) == 1
    for b in (0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            gap(1, b)


def test_first_mismatch():
    x = {
        "novel": 0,
        "unseen": 1,
        "levels": {"incidence": 1},
        "outputs": {"first": {"scores": {"graph": 0}}},
    }
    with pytest.raises(ValueError, match="Different first"):
        audit(x, x, x, x, [], {})


def test_denominator():
    with pytest.raises(ValueError, match="Incomplete"):
        tables([{"novel": 0}] * 500)
