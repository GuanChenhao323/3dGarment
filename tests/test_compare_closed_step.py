from compare_closed_step import MODES, summarize


def test_transitions():
    rows = []
    for tag, t, p in [("other", 1, 0), ("other", 1, 1), ("modal", 0, 1)]:
        s = {
            "scores": {
                "trained": {"feasible": t},
                "predicted": {"feasible": p},
                "declared": {"feasible": 1},
            },
            "within": 1,
        }
        rows.append({"population": tag, **dict.fromkeys(MODES, s)})
    records = [
        r
        for r in summarize(rows)
        if r["policy"] == "predicted" and r["method"] == "free"
    ]
    assert [(r["cases"], r["gain"], r["loss"], r["tie"]) for r in records] == [
        (3, 1, 1, 1),
        (2, 0, 1, 1),
    ]
