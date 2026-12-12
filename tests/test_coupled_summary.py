import pytest
from summarize_coupled import ARMS, MODES, summarize


def fixture():
    return [
        {
            "mode": mode,
            "method": method,
            "rank": i,
            "valid": 1,
            "iou_ppm": 100 + i + int(mode == "coupled"),
            "f1_ppm": 500000,
            "cd_um": 1,
        }
        for mode in MODES
        for method in ARMS
        for i in range(1, 5)
    ]


def test_paired_order_and_unit():
    totals, effects = summarize(fixture()[::-1], 4, True)
    assert len(totals) == 8 and len(effects) == 21
    assert effects[0]["higher"] == 4 and effects[0]["lo_x1e6"] == 1000000
    assert effects[-1]["same"] == 4


def test_duplicate_missing_failed():
    data = fixture()
    for bad in [data[:-1], data + [data[0]], data[:-1] + [{**data[-1], "valid": 0}]]:
        with pytest.raises(ValueError):
            summarize(bad, 4, True)
