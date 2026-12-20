import pytest

from experiments.structure.cross_draft_contact import (
    contacts,
    pooled,
    rotate,
    transfer,
    uniform,
)


def test_lengths():
    assert pooled("a", "b", 100, 101) == 0
    assert pooled("a", "b", 0, 10) is None
    assert pooled("a", "b", 100, 110) == ["gather", "b", 1.1]
    assert pooled("a", "b", 108, 100) == ["ease", "a", pytest.approx(0.08)]


def test_uniform():
    assert uniform([0, 0]) == 0
    assert uniform([0, ["ease", "p", 0.03]]) is None
    assert uniform([["ease", "p", 0.03], ["ease", "q", 0.03]]) is None
    assert uniform([["ease", "p", 0.03], ["ease", "p", 0.05]]) == ["ease", "p", 0.04]


def test_aggregate(monkeypatch):
    class C:
        def __init__(self, n):
            self.n = n

        def length(self):
            return self.n

    monkeypatch.setattr(
        "experiments.structure.cross_draft_contact.curve",
        lambda p, i: C(p["values"][i]),
    )
    g = {
        "panels": [
            {"name": "p", "values": [70, 40]},
            {"name": "q", "values": [50, 50]},
        ],
        "stitches": [[["p", 0], ["q", 0], 0], [["q", 1], ["p", 1], 1]],
        "relations": [["gather", 0, 1.4], ["gather", 1, 1.6]],
    }
    d = contacts(g)
    assert d["emission"]["p", "q"] == ["gather", "p", 1.5]
    assert d["length"]["p", "q"] == ["gather", "p", 1.1]


def test_cross_draft():
    key = ("a", "z")
    a = {"emission": {key: ["ease", "z", 0.05]}, "length": {key: 0}}
    b = {"emission": {key: 0}, "length": {}}
    pool = rotate({1: a, 5: b})
    plan = {
        "graph": {
            "stitches": [
                [["z", 7], ["a", 0], 1],
                [["a", 2], ["z", 1], 0],
                [["z", 4], ["z", 2], 0],
            ]
        },
        "votes": {"ordinal": {"ops": [0, 0, ["gather", 1, 1.4]]}},
    }
    x, c = transfer(plan, pool[1])
    assert c == dict.fromkeys(
        ("emission", "emission_shift", "length", "length_shift"), 2
    )
    assert x["votes"]["emission"]["ops"] == [
        ["ease", 0, 0.05],
        ["ease", 1, 0.05],
        ["gather", 1, 1.4],
    ]
    assert x["votes"]["emission_shift"] == plan["votes"]["ordinal"]
    assert x["votes"]["length"] == x["votes"]["length_shift"]
    assert transfer(plan, [])[1] == {}


def test_unsewn_panel_keeps_isolated_node():
    from audit_ordered_instructions import annotated

    from experiments.structure.cross_draft_contact import verify_map

    g = annotated(({"x": 3, "y": 4, "loose": 3}, [(("x", 1), ("y", 2), 0)]), ops=[0])
    pairs = [(u, u) for u in (("x", 1), ("y", 2), ("loose", -1))]
    assert len(verify_map(g, g, pairs)) == 3
    for bad in [
        pairs[:2],
        pairs + pairs[:1],
        [(pairs[0][0], pairs[2][1]), pairs[1], (pairs[2][0], pairs[0][1])],
    ]:
        with pytest.raises(ValueError):
            verify_map(g, g, bad)
