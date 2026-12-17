import pytest
from summarize_amount_selector import METHODS, gate, merge, tables


def test_strict_superiority_and_noninferiority():
    scores = [
        {
            "method": k,
            "support": "all",
            "joint": 10 + int(k == "image"),
            "verified": 15,
            "t1_fail": 2,
            "iou_sum": 3,
            "f1_sum": 4,
        }
        for k in METHODS
    ]
    pairs = [
        {
            "method": "image",
            "control": "median",
            "metric": "joint",
            "lo_ppm": 1,
            "graph_lo": 1,
        }
    ]
    assert gate(scores, pairs)["advance"]
    for metric in ["lo_ppm", "graph_lo"]:
        assert not gate(scores, [{**pairs[0], metric: 0}])["advance"]
    for k in ("frequency", "shuffle"):
        assert not gate(
            [{**s, "joint": 11} if s["method"] == k else s for s in scores], pairs
        )["advance"]
    for metric, v in {"verified": 14, "t1_fail": 3, "iou_sum": 2, "f1_sum": 3}.items():
        assert not gate(
            [{**s, metric: v} if s["method"] == "image" else s for s in scores], pairs
        )["advance"]


def test_independent_audit_and_budget():
    common = {"rank": 1, "input": {"draw": "a"}, "blocked": 0, "available": 1}
    a = dict(
        **common, summary={k: {"hits": 5, "full_rule": 1, "match": 5} for k in METHODS}
    )
    g = dict(
        **common,
        scores={
            k: {
                "hits": 5,
                "full_rule": 1,
                "matched": 5,
                "valid": 1,
                "joint": 0,
                "verified": 0,
                "strict": 0,
                "t2": 0,
                "peak_um": 10000,
            }
            for k in METHODS
        },
    )
    assert merge(g, a) is g
    with pytest.raises(ValueError):
        merge(g, {**a, "input": {"draw": "b"}})
    for m, v in {"hits": 4, "peak_um": 10001, "joint": 1, "matched": 4}.items():
        other = {**g["scores"], "image": {**g["scores"]["image"], m: v}}
        with pytest.raises(ValueError):
            merge({**g, "scores": other}, a)
    with pytest.raises(ValueError):
        tables([])
