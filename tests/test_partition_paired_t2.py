import pytest
from partition_paired_t2 import METHODS, assemble, partitions


def group(i, a, b, x, y):
    return [
        {
            "rank": i,
            "arm": k,
            "method": m,
            "status": "ok",
            "matched": 1,
            "n_gt": 1,
            "n_pred": 1,
            "unmatched": 0,
            "missing": 0,
            "complete": c,
            "max_l1_mm": 0,
            "t2": t,
            "strict": t * c,
        }
        for k, ms in METHODS.items()
        for m in ms
        for c, t in [(a, x) if k == "geometry" else (b, y if m == "predicted" else 0)]
    ]


def test_paired_cancellation():
    data = group(1, 1, 1, 1, 0) + group(2, 0, 0, 0, 1) + group(3, 1, 0, 1, 1)
    table = partitions(assemble(data, 3))
    total = [
        r
        for r in table
        if r["support"] == "all"
        and r["end"] == "program_predicted"
        and r["start"] == "geometry_raw"
    ]
    assert [(v["metric"], v["gain"], v["loss"], v["net"]) for v in total] == [
        ("t2", 1, 1, 0),
        ("strict", 0, 2, -2),
    ]
    assert sum(r["n"] for r in table if r["support"] != "all") == 36
    with pytest.raises(ValueError):
        assemble(data + data[:1], 3)
    data[0]["matched"] = 0
    with pytest.raises(ValueError):
        assemble(data, 3)
