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


def test_published_support_counts_distinguish_missing_and_missed():
    from experiments.structure.incident_support import FIRST
    from tests.test_plan_evidence_tables import read

    data = {(r["scope"], r["scale"]): r for r in read("incident_support")}
    for r in data.values():
        assert r["hit"] <= min(r["target"], r["pred"])
        assert r["target"] == r["hit"] + r["miss_absent"] + r["miss_supported"]
        assert r["miss_absent"] <= r["absent"] <= r["rare"]
        assert r["common"] <= r["supported"] <= r["n"]
    for r in read("incident_first"):
        assert sum(r[k] for k in FIRST) == r["n"]
        for field in ("pair", "count", "kind", "directed"):
            assert (
                data[r["scope"], field]["exact"]
                == data[r["scope"], "panel_" + field]["exact"]
            )
            assert (
                data[r["scope"], field]["supported"]
                >= data[r["scope"], "panel_" + field]["supported"]
            )
        assert r["pass"] == data[r["scope"], "panel_directed"]["exact"]
