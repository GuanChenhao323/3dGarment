import pytest
from compare_vertex_transfer import OUTCOMES, SYSTEMS, pack, summarize


def record(success, unseen=0):
    r = {"rank": 1, "unseen": unseen}
    for m, k in SYSTEMS:
        r.setdefault(m, {})[k] = {
            **dict.fromkeys(OUTCOMES, 0),
            "valid": 1,
            "independent": success,
            "iou_ppm": success * 100,
        }
    return r


def test_two_images_have_paired_effects():
    with pytest.raises(ValueError):
        pack(record(1), record(0, 1))
    rows = summarize([pack(record(0), record(1))])
    assert rows[1]["metric"] == "independent" and rows[1]["ppm"] == 1000000
    assert rows[4]["metric"] == "iou_ppm" and rows[4]["ppm"] == 100
    assert rows[-1]["ppm"] == 0
