import pytest
import rematch_nested_ease as r


def test_selector():
    row = {"paths": {}}
    old = {}
    values = dict.fromkeys(r.FINAL, 0)
    old["equal"] = dict(values, iou_ppm=2)
    for h in r.HEADS:
        row["paths"][h] = {"selected": (h == "program"), "source": "equal"}
        row[h] = {m: {"complete": 0, "verified": 0, "stable_cut": 0} for m in r.MODES}
        old[h] = dict(values, iou_ppm=1)
    res = r.combine(row, old, {}, False)
    assert res["program"]["adaptive"]["iou_ppm"] == 2
    assert res["measured"]["adaptive"]["iou_ppm"] == 1
    assert res["measured"]["robust"]["iou_ppm"] == 2
    old["equal"]["verified"] = 1
    with pytest.raises(ValueError):
        r.combine(row, old, {}, False)


def test_stale_gate():
    with pytest.raises(ValueError):
        r.check(
            {"stable_cut": 0, "verified": 0, "complete": 0},
            {"t2": 1, "strict": 1, "stable_cut": 0, "verified": 0},
        )
