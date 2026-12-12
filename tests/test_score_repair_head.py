import pytest

pytest.importorskip("torch")
from score_anonymous import KEYS
from score_repair_head import (
    ALL,
    EXTRA,
    METHODS,
    fixed,
    reduce_rows,
    summarize,
    summarize_fixed,
)


def test_failed_generation():
    d = {"rank": 1, "status": "limit"}
    ctrl = {"rank": 1, "unseen": 1, "legal": {"program": {"raw": {"valid": 0}}}}
    row = fixed(1, ctrl, {a: d for a in ALL})
    summary = summarize_fixed([row])
    assert len(summary) == 10
    assert all(t["n"] == 1 and not t["valid"] and not t["ceiling"] for t in summary)
    with pytest.raises(ValueError):
        summarize_fixed([row, row])


def test_denom_and_motion():
    a = {
        "valid": 1,
        "mean_vertex_um": 1000,
        "max_vertex_um": 3000,
        "iou_ppm": 700000,
        "cd_um": 510,
    }
    b = dict.fromkeys(a, 0)
    t = reduce_rows([a, b])
    assert t == dict(a, iou_ppm=350000)
    bad = dict.fromkeys((*KEYS, *EXTRA), 0)
    row = {"rank": 1, "unseen": 0, **{a: {m: bad for m in METHODS} for a in ALL}}
    with pytest.raises(ValueError):
        summarize([row])
    bad["generation_rejected"] = 1
    table, contrasts = summarize([row])
    assert all(t["generation_rejected"] == t["n"] == 1 for t in table)
    assert all(t["tied"] == 1 for t in contrasts)
