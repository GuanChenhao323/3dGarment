from score_gather_sources import report, trace


def test_label_only_and_accidental_tie():
    rows = [
        {"ratio": 1.25, "call": j // 2, "params": ["x"] if j < 2 else []}
        for j in range(3)
    ]
    before = [{"ratio": 1.25, "physical": 1.25}] * 3
    after = [
        {"ratio": 1.26, "physical": 1.26},
        {"ratio": 1.27, "physical": 1.25},
        before[2],
    ]
    r = {
        "rows": rows,
        "probe": {
            "before": before,
            "edits": [{"path": "x", "status": "ok", "observed": after}],
        },
    }

    def lookup(k):
        return {
            v["method"]: v
            for v in report([{"rank": 1, "records": trace(r, [[0], [1, 2]])}])[
                k + ".csv"
            ]
        }

    d = lookup("label")
    assert d["value"]["extra"] == 2
    assert d["call"]["exact"] == 2
    assert d["lineage"]["replay"] == 0
    assert d["solo"]["miss"] == 2
    assert d["parameter"]["all_seeds_exact"] == 1
    a = lookup("material")
    assert a["parameter"]["extra"] == 1
    assert a["solo"]["exact"] == 1
    assert "replay" not in a["solo"]
