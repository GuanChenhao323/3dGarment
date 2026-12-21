from experiments.structure import grade_selected_graph as g


def test_budget_and_selected():
    matches = [dict.fromkeys(g.stage.prior.FIELDS, int(i == 6)) for i in range(10)]
    v = g.measures({"full": list(range(10)), "single": [3], "first": [6]}, matches)
    assert (
        v["full"]["first_hit"] == 7
        and v["full"]["sixteen"] == 1
        and not v["full"]["four"]
    )
    assert not v["single"]["available"] and v["first"]["graph"]
    row = {
        "ordered": {"y": {"common": 1}},
        "positions": {"a": ["x", "y"], "b": ["y", "x"]},
    }
    assert not g.choice(row, "a")
    assert (
        g.choice(row, "b") == g.choice(row, "all") == g.choice(row, "complete") == ["y"]
    )


def test_selector_gate():
    data = [
        {"support": t, "method": m, "graph": v}
        for t, m, v in (
            ("novel", "star", 8),
            ("novel", "coupled", 6),
            ("novel", "pair", 7),
            ("novel", "shift", 1),
            ("all", "star", 321),
            ("all", "coupled", 321),
        )
    ]
    assert g.decision(data)["advance"] == 1
    data[2]["graph"] = 8
    assert not g.decision(data)["advance"]
