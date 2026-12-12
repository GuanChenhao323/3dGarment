import pytest

pytest.importorskip("torch")
from compare_local_vertex import BASE, RULES, local_paths, summarize


def test_local_comparison_rejects_different_pairing():
    with pytest.raises(ValueError):
        local_paths(
            {
                "local": {"status": "ok", "geometry": {"stitches": [1]}},
                "paired": {"geometry": {"stitches": [2]}},
            }
        )


def test_same_policy_and_contrast_direction():
    row = {"rank": 1, "unseen": 0, "exact": 1, "collapsed": 1}
    for m in ("paired", "local"):
        row[m] = {
            k: {
                **dict.fromkeys(BASE, 0),
                "valid": 1,
                "verified": int(k == "program" and m == "paired"),
            }
            for k in RULES
        }
    table, effects, grouped = summarize([row])
    assert len(table) == 12 and len(grouped) == 24
    v = [r for r in effects if r["metric"] == "verified" and r["support"] == "total"]
    assert [r["ppm"] for r in v] == [0, 0, 1000000]
