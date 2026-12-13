from audit_part_aux import RULES, change, summarize


def test_change():
    full = dict.fromkeys(("valid", "degrees", "oriented", "collapsed", "exact"), 1)
    for k, name in zip(
        full, ("reject", "degree", "order", "gap", "split"), strict=True
    ):
        miss = {**full, k: 0, "exact": 0}
        assert change(full, miss) == "loss_" + name
        assert change(miss, full) == "gain_" + name
    assert change(full, full) == "retained"


def test_transition_counts():
    scores = {
        m: {k: {"verified": int(k == "independent")} for k in RULES}
        for m in ("plain", "both")
    }
    rows = [
        {
            "rank": 1,
            "unseen": 1,
            "family": "other",
            "transition": "neither",
            "scores": scores,
        }
    ]
    for tables in summarize(rows).values():
        for r in tables:
            assert (
                r["gain_fixed"] == r["gain_equal"] == int(r["policy"] == "independent")
            )
