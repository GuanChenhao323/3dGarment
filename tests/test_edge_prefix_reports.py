from paper.plot_closure_transfer import read


def test_prefix_denominators_and_gate():
    raw = read("edge_prefix")
    assert [x["mode"] for x in raw] == ["base", "restore", "project"]
    rows = [{k: int(v) for k, v in x.items() if k != "mode"} for x in raw]
    base = rows[0]
    assert base["same"] == base["n"] == 6 and base["moves"] == base["censored"] == 0
    for v in rows:
        assert (
            v["n"]
            == sum(v[k] for k in ("earlier", "same", "short", "gap", "meaningful"))
            == 6
        )
        assert 400 * v["censored"] <= v["clear_steps"] <= 2400
        assert v["delay"] == v["clear_steps"] - base["clear_steps"]
        assert 0 <= v["final"] <= v["affected"] <= 40 * (6 - v["censored"])
        assert v["final"] <= v["final_pairs"] and v["gap"] <= v["gap_over"]
        assert v["present"] + v["later"] >= 6 - v["censored"]
        assert v["eligible"] == int(
            v["meaningful"] >= 3
            and not v["earlier"]
            and v["affected"] <= base["affected"]
            and v["final"] <= base["final"]
        )
