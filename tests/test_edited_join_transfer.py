from types import SimpleNamespace

from experiments.structure.edited_join_transfer import assess, base, bind, ordered


def test_direction_comes_from_reference_and_same_edge_order_is_required(monkeypatch):
    a, b = ("p", 0), ("q", 1)
    l = {"gt": [["x", 0], ["y", 3]], "type": "gather", "stitch": 0}
    u, v = map(tuple, l["gt"])
    truth = {ordered.pair(u, v): ("gather", v, 1.5, 100)}
    k, op, L = bind(SimpleNamespace(a=a, b=b), truth, l)
    assert k == (v, u) and op[1:3] == [b, a]
    table = {k: (0, True, op, L)}
    monkeypatch.setattr(base, "residual", lambda q, r: 3)
    assert assess(table, 1, [op], [l], [l])["correct_stable"] == {k}
    z = assess(table, 1, [op], [l], [{**l, "gt": l["gt"][::-1]}])
    assert z["satisfied"] == {k} and not z["stable"]
    z = assess(table, 1, [["gather", a, b, 1.5]], [l], [l])
    assert z["stable"] == {k} and not z["command"]


def test_flip_and_missing_projection():
    k = (("p", 1), ("q", 2))
    op = ["gather", *k, 1.2]
    for flag in (True, False):
        z = assess({k: (0, flag, op, 100)}, None, [], [], [])
        assert z["mapped"] == {k} and bool(z["oriented"]) == flag
        assert not z["stable"]
