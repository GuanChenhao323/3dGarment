from types import SimpleNamespace

from experiments.structure.edit_map_crossing import compare, summarize, transferred


def test_crossing_keeps_endpoint_order_and_flip():
    x = ("p", 1)
    y = ("q", 0)
    s = SimpleNamespace(a=("a", 0), b=("b", 1), flip=0)
    z = transferred([s], {s.a: y, s.b: x}, {frozenset((x, y)): 1})
    assert z == {frozenset((x, y)): (0, (y, x), False)}
    e = compare(
        {(x, y)},
        {"gg": {}, "ng": z, "gn": {}, "nn": z},
        {"p": 1, "q": 2},
        {"p": 5, "q": 6},
    )
    assert e[2:] == (1500, 5500)
    scores, rows = summarize([("physical", 1, e)])
    r = next(
        r
        for r in rows
        if r["endpoint"] == "physical" and r["event"] == "panel_only_fix"
    )
    assert r["n"] == r["cost_pairs"] == r["over_three"] == 1
    assert all(not s.get("oriented") for s in scores)


def test_absent_panel_has_no_measured_cost():
    e = compare({(("a", 0), ("b", 1))}, {}, {"a": 6}, {"a": 1, "b": 2})
    assert e[2:] == (None, 1500)
