from draw_live_address import owners


def test_order_and_reuse():
    x = {"beam": [], "picks": {"sum": None, "mean": None}}
    y = {
        "beam": [{"actions": [5], "logp": -5.0}, {"actions": [1, 2], "logp": -6.0}],
        "picks": {"sum": 0, "mean": 1},
    }
    use, p = owners({"plain": x, "rounds": y, "recent": y})
    assert use == {"plain": "plain", "rounds": "rounds", "recent": "rounds"}
    assert p == {"plain": None, "rounds": [1, 2]}
