from experiments.structure import bind_contact_roles as stage
from experiments.structure.bind_contact_roles import bind, inventory


def test_self_join():
    assert inventory(("a", "a"), [4, 3, 2, 0]) == (0, 1, 3, 3)
    assert inventory(("a", "b"), [4, 3, 2, 0]) == (0, 2, 3, 4)


def test_preserve_and_reverse(monkeypatch):
    layout = ({"x": 2, "y": 2}, [(("y", 1), ("x", 0), 0), (("x", 1), ("y", 0), 1)])
    monkeypatch.setattr(stage, "named", lambda _: layout)
    plan = {"operations": [0, ["gather", 1, 1.23]]}
    request = stage.m.pack(("x", "y"), {("x", "y"): (1, 4)})
    bank = {("x", "y", (1, 4)): ((1, 4), (0.05, 1.56))}
    assert bind(plan, request, bank) == [["ease", 1, 0.05], ["gather", 1, 1.23]]
    assert plan["operations"][0] == 0
