from experiments.structure.grade_contact_roles import assess, network, reverse


def test_rename_checks_direction():
    a = (("a", "b"), {("a", "b"): (1, 3), ("a", "a"): (0,)})
    b = (("y", "z"), {("y", "z"): (2, 4), ("z", "z"): (0,)})
    assert reverse(reverse((0, 1, 2, 3, 4))) == (0, 1, 2, 3, 4)
    r = assess(a, b, network(b))
    assert r["directed"] == r["kind"] == r["graph"] == 1
    b[1]["y", "z"] = (1, 4)
    r = assess(a, b, network(b))
    assert r["kind"] and not r["directed"]
    b[1]["y", "z"] = (0, 4)
    r = assess(a, b, network(b))
    assert r["graph"] and not r["kind"]


def test_panel_bijection_is_shared_across_contacts():
    a = (("a", "b", "c"), {("a", "b"): (1,), ("a", "c"): (1,)})
    b = (a[0], {("a", "b"): (1,), ("a", "c"): (2,)})
    r = assess(a, b, network(b))
    assert r["named_kind"] and not r["directed"]
