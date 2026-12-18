from grade_local_draft_guidance import blockage, changes, decision, slots


def test_unused_panel_and_neighbours():
    one = ({0: 3, 1: 3}, [((0, 1), (1, 0), 0)])
    extra = ({0: 3, 1: 3, 2: 5}, one[1])
    assert blockage(one, extra) == "feasible"
    assert blockage(extra, ({0: 3, 1: 3}, [((0, 0), (0, 1), 0)])) == "panel_count"
    loops = (one[0], [((0, 0), (0, 1), 0), ((1, 1), (1, 0), 0)])
    twice = (one[0], [*one[1], ((0, 2), (1, 2), 0)])
    assert blockage(loops, twice) == "neighbors"
    assert blockage(one, loops) == "stitch_count"
    assert blockage(None, one) == "rejected"


def test_order_and_flip():
    a = slots(({0: 3, 1: 4}, [((0, 2), (1, 1), 0)]), ["a", "b"])
    b = slots(({"b": 4, "a": 3}, [(("b", 1), ("a", 2), 0)]))
    assert a == b
    c = {**b, ("a", "b"): ((2, 1, 1),)}
    z = changes(a, c, b)
    assert z["panel_changed"] == 0 and z["link_loss"] == z["link_changed"] == 1
    assert changes(c, a, b)["link_gain"] == 1


def test_gate():
    def row(k, n):
        return {
            "support": "all",
            "method": k,
            "incidence": n,
            "oriented": 4,
            "exact": 3,
        }

    r = [row("joint", 5), row("local", 6), row("shift", 4)]
    r.extend({**row(k, 1), "support": "novel"} for k in ("local", "joint"))
    assert decision(r)["draw"]
    r[2]["incidence"] = 6
    assert not decision(r)["draw"]
    r[2]["incidence"] = 0
    r[3]["incidence"] = 0
    assert not decision(r)["draw"]
