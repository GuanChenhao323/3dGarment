from collections import Counter, defaultdict

from audit_ordered_instructions import annotated

from experiments.structure.incident_support import bundles, fields, score


def test_direction_and_order():
    x, y = ("x", 0), ("y", 1)
    one = annotated(({"x": 2, "y": 2}, [(x, y, 1)]), ops=[["gather", 0, 1.2]])
    two = annotated(({"x": 2, "y": 2}, [(y, x, 0)]), ops=[["gather", 1, 1.6]])
    assert bundles(one) == bundles(two)
    assert bundles(one)[1][("x", "y")] == (3,)


def test_joint_support():
    a = (("x", "y", "z"), {("x", "y"): (0,), ("x", "z"): (1,)})
    bank = defaultdict(Counter)
    for k, v in a[1].items():
        for name, row in fields(k, {k: v}).items():
            bank[name].update(row)
    b = (a[0], {("x", "y"): (0,), ("x", "z"): (2,)})
    tag, z = score(a, b, bank)
    assert tag == "directed" and z["directed"]["supported"] == 1
    assert z["panel_directed"]["absent"] == 1 and not z["panel_directed"]["supported"]
