import pytest

pytest.importorskip("torch")
from predict_metric_edges import verify


def test_no_skipped_or_rewired():
    rows = [{"rank": 1, "status": "ok"}, {"rank": 2, "status": "limit"}]
    verify(rows, rows, rows, 2)
    with pytest.raises(ValueError):
        verify(rows, rows, rows[::-1], 2)
    with pytest.raises(ValueError):
        verify(rows, rows, rows[:1], 2)
