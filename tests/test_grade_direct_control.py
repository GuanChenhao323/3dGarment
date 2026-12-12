import pytest
from grade_direct_control import (
    ARMS,
    CONTRASTS,
    FIELDS,
    METRICS,
    RAW,
    RULES,
    aggregate,
    compare,
    summarize,
)


def test_every_design_stays_in_mean():
    good = {**dict.fromkeys(FIELDS, 0), "valid": 1, "iou_ppm": 900000, "cd_um": 180}
    failure = {**dict.fromkeys(FIELDS, 0), "generation_rejected": 1}
    out = aggregate([good, failure], FIELDS)
    assert (
        out["iou_ppm"] == 450000
        and out["cd_um"] == 180
        and out["generation_rejected"] == 1
    )
    with pytest.raises(ValueError, match="Dropped"):
        aggregate([dict.fromkeys(FIELDS, 0)], FIELDS)


def test_crossed_effects():
    rows = [
        {
            "rank": 1,
            "unseen": 0,
            **{
                m: {
                    "raw": dict.fromkeys(RAW, 0),
                    **{
                        k: {
                            **dict.fromkeys(FIELDS, 0),
                            "valid": 1,
                            "iou_ppm": int(m == "direct") * 100
                            + int(k == "program") * 300,
                        }
                        for k in RULES
                    },
                }
                for m in ARMS
            },
        }
    ]
    table, tests = summarize(rows)
    assert len(table) == 12 and len(tests) == 2 * len(CONTRASTS) * len(METRICS)
    selected = [
        v["ppm"] for v in tests if v["metric"] == "iou_ppm" and v["support"] == "total"
    ]
    assert selected == [100] * 3 + [300] * 4 + [400]


def test_replay_changes_stop_before_rematching():
    with pytest.raises(ValueError, match="Changed replay"):
        compare(
            {"direct": {"drawing": {}, "solutions": {"program": {"a": 2}}}},
            {"direct": {"drawing": {}, "solution": {"a": 0}}},
            None,
        )
