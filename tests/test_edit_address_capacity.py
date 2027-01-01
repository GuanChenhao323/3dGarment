from experiments.structure.edit_address_capacity import coverage, events, table


def test_each_address_relaxation_and_direction():
    a = ("p", 0)
    b = ("q", 0)
    s = {"p": 3, "q": 2}
    seams = [(b, a, 1), (("p", 1), ("q", 1), 0)]
    ops = [["gather", 1, 1.1], 0]
    for pair, first in [
        ((a, b), "gather"),
        ((b, a), "direction"),
        ((("p", 1), ("q", 1)), "pair"),
        ((a, ("q", 1)), "endpoints"),
        ((("p", 2), b), "slots"),
        ((("p", 3), b), "panels"),
    ]:
        r = coverage({pair}, set(), s, seams, ops)
        assert next(k for k, v in r.items() if v) == first


def test_parallel_links_need_distinct_witnesses():
    a = ("p", 0)
    b = ("q", 0)
    r = coverage(
        {(a, b), (("p", 1), ("q", 1))},
        {(a, b)},
        {"p": 2, "q": 2},
        [(a, b, 0)],
        [["gather", 0, 1.2]],
    )
    assert r["adjacency"] == r["variable"] == 1 and r["slots"] == 2


def test_inactive_seed_and_filtering_are_disjoint(monkeypatch):
    from experiments.structure import query_gather_response as prior

    x = (("p", 0), ("q", 0))
    y = (("p", 1), ("q", 1))
    monkeypatch.setattr(
        prior.ordered, "named", lambda p: ({"p": 2, "q": 2}, [(*x, 1), (*y, 0)])
    )
    case = (
        2,
        x,
        {"all": {y}, "tied": set()},
        [("physical", {x, y}), ("physical", {y}), ("physical", set())],
    )
    rows = list(events(1, case, {"operations": [["gather", 0, 1.3]] * 2}, 1))
    d = {
        r["stage"]: r["full"]
        for r in table(rows)
        if r["endpoint"] == "physical"
        and r["group"] == "unseen"
        and r["scope"] == "all"
    }
    assert d["inactive_available"] == d["filtering"] == 1 and d["variable"] == 2
