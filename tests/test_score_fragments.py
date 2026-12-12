import pytest

pytest.importorskip("torch")
import score_fragments as sf


def fake(i):
    return {
        k: int(k == "generation_rejected" and i == 2 or k == "valid" and i == 1)
        for k in sf.KEYS
    }


def test_paired_denominator(monkeypatch):
    def score(i, *args):
        return {m: fake(i) for m in sf.METHODS}, {}

    monkeypatch.setattr(sf, "score", score)
    monkeypatch.setattr(sf, "interval", lambda x: [(0, 0, 0)] * x.shape[1])
    obj = {m: {"draw": {}, "rules": {}, "mean": 2} for m in sf.MODES}
    rows = [sf.evaluate_row(i, obj, None, None, i - 1) for i in (1, 2)]
    rows[0]["mixed"]["raw"].update(cd_um=200, iou_ppm=600000)
    assert rows[0]["paths"]["mixed"] == {"reuse": "whole"}
    table, diff = sf.summarize(rows)
    assert len(table) == 30 and len(diff) == 351
    assert table[0]["cd_um"] == 200 and table[0]["iou_ppm"] == 300000
    assert table[0]["generation_rejected"] == 1
    obj["mixed"]["rules"] = {"changed": True}
    with pytest.raises(ValueError):
        sf.evaluate_row(1, obj, None, None, 1)
