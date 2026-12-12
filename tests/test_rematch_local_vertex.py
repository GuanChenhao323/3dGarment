import pytest

pytest.importorskip("torch")
from rematch_local_vertex import EXTRA, KEYS, RULES, check, summarize


def test_compare_only_identical_verified_cohort():
    a = {k: {**dict.fromkeys((*KEYS, *EXTRA), 0), "valid": 1} for k in RULES}
    b = {k: {**v, "iou_ppm": 1000} for k, v in a.items()}
    check(b, a)
    totals, effects = summarize(
        [{"rank": 1, "unseen": 0, "local": a, "paired": b}], True
    )
    assert len(totals) == 12
    assert all(v["ppm"] == 1000 for v in effects if v["metric"] == "iou_ppm")
    b["program"]["verified"] = 1
    with pytest.raises(ValueError):
        check(b, a)
