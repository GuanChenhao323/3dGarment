from paper.plot_closure_transfer import read


def test_correspondence_and_bounds():
    counts = {
        r["group"]: r for r in read("graph_vote_transfer") if r["winner"] == "vote"
    }
    assert len(counts) == 4
    for r in read("vote_reach"):
        d = {k: int(v) for k, v in r.items() if k != "group"}
        assert (
            d["n"]
            == int(counts[r["group"]]["matching"])
            == d["panel"] + d["edge"] + d["tied"]
        )
        assert (
            0
            <= d["both"]
            <= d["projected"]
            <= d["feasible"]
            <= d["direction"]
            <= d["endpoint"]
        )
        assert d["endpoint"] <= min(d["gather"], d["other"]) <= d["n"]
        assert d["both"] <= d["compatible"] <= min(d["program"], d["feasible"])
        assert d["coordinates"] == int(d["feasible"] * 2 < d["n"])
