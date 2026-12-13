from replay_unseen_actions import addresses, compare, table


def test_marginal_and_pair():
    def case(a, b):
        def counts(x):
            return {
                "complete": x,
                "reference": x,
                "t2": x,
                "verified": x,
                "declared": x,
                "iou_ppm": x * 100,
                "f1_ppm": x * 200,
            }

        return {
            "novel": a,
            "population": "other" if b else "ordinary",
            "selected": counts(a),
            "given": counts(b),
            "direct": {"address": b, "clean": 0, "joint": 0},
        }

    rows = [case(0, 1), case(1, 0), case(0, 0)]
    t = table(rows)
    assert t[1]["cases"] == 3 and t[1]["iou_ppm"] == 33 and t[3]["cases"] == 1
    assert all(
        r["gain"] == r["loss"] == r["tie"] == 1
        for r in compare(rows)
        if r["subset"] == "all"
    )


def test_rejected_has_no_direct_geometry():
    assert addresses(None, {"drawing": {"status": "limit"}}) == {
        "address": 0,
        "joint": 0,
        "clean": 0,
    }
