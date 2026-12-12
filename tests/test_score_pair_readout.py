import pytest

pytest.importorskip("torch")
import score_pair_readout as s


def test_accounting(monkeypatch):
    monkeypatch.setattr(s, "interval", lambda x: [(0, 0, 0)] * x.shape[1])
    d = {"rank": 1, "status": "limit", "unseen": 1}
    row = s.solve(1, d, d, d, d, d, d, None)
    result = s.rematch(1, d, d, row, None)
    for r, full in ((row, False), (result, True)):
        table, diffs = s.summarize([r], full)
        assert all(t["generation_rejected"] == t["n"] == 1 for t in table)
        assert all(t["tied"] == 1 for t in diffs)


def test_directional_quality():
    a, b = ["a", 1], ["b", 2]
    real = [["gather", a, b, 1.5]]
    prediction = [["gather", b, a, 1.5]]
    v = s.quality(prediction, real)
    assert v["ref_non_equal"] == v["ref_gather"] == 1 and not v["correct_gather"]
    assert s.quality(real, real)["correct_role"] == 1
    assert s.quality(real, [["seam_equal", b, a]])["false_non_equal"] == 1
