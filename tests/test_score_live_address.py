from score_live_address import FIELDS, score


def test_rank_and_rejection():
    block = {"beam": [], "picks": {"mean": None, "sum": None}}
    assert not any(score(block, None, None, {})["any"].values())
    p = {
        "beam": [{"actions": [1], "logp": -1.0}, {"actions": [2, 3], "logp": -1.25}],
        "picks": {"mean": 1, "sum": 0},
    }
    cache = {(1,): dict.fromkeys(FIELDS, 1), (2, 3): dict.fromkeys(FIELDS, 0)}
    z = score(p, None, None, cache)
    assert z["mean"]["exact"] == 0 and z["any"]["exact"] == 1
