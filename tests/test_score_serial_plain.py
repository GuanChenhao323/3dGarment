import pytest

pytest.importorskip("torch")
import score_serial_plain as s


def test_three_arms_and_rejections(monkeypatch):
    monkeypatch.setattr(s, "interval", lambda d: [(0, 0, 0)] * d.shape[1])

    def make(i):
        row = {"rank": i, "unseen": i - 1}
        for arm in s.ARMS:
            row[arm] = {}
            for method in s.METHODS:
                t = dict.fromkeys(s.KEYS, 0)
                if i == 2 and arm == "plain":
                    t["generation_rejected"] = 1
                else:
                    t.update(valid=1, iou_ppm=500000, cd_um=500, t2=1)
                row[arm][method] = t
        return row

    data = [make(1), make(2)]
    a, b = s.summarize(data)
    assert len(a) == 45 and len(b) == 297
    assert a[0]["iou_ppm"] == 250000 and a[0]["cd_um"] == 500
    r = next(v for v in b if v["metric"] == "t2")
    assert r["baseline"] == "raw" and r["higher"] == 1 and r["tied"] == 1
    data[1]["plain"]["raw"]["generation_rejected"] = 0
    with pytest.raises(ValueError):
        s.summarize(data)
