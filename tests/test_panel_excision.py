from audit_panel_excision import boundary, obstacle, opportunity, search


def design(n=5, f=0, j=1):
    return {"a": 3, "b": 4, "c": n}, [(("a", 0), ("b", 0), 0), (("b", j), ("c", 0), f)]


def test_slot_and_flip():
    a = design()
    assert search(a, design(7))["fixed"]["cost"] == 1
    for b in [design(7, 1), design(7, j=2)]:
        z = search(a, b)
        assert set(z) == {"relaxed"} and z["relaxed"]["cost"] == 1


def test_insertion():
    a = ({"x": 3, "y": 4}, [(("x", 1), ("y", 2), 0)])
    z = search(a, design())
    assert set(z) == {"relaxed"} and z["relaxed"]["draw"] == []
    assert search(design(), a)["relaxed"]["target"] == []


def test_guard_and_double():
    a = design()
    a[0]["d"] = 6
    b = design(7)
    b[0]["e"] = 8
    assert search(a, b)["fixed"]["cost"] == 2
    assert not search(({"x": 3}, []), ({"x": 4}, []))
    assert not search(({"x": 3, "y": 4}, []), ({"a": 3, "b": 5}, []))


def test_caps_and_rotation():
    x = ((), {"x": 1, "y": 4}, [(("x", 0), ("y", 0), 0)], [(("y", 1), 0)])
    y = ((), {"a": 1, "b": 4}, [(("a", 0), ("b", 3), 0)], [(("b", 0), 0)])
    assert boundary(x, True) == boundary(y, True)
    assert boundary(x, False) != boundary(y, True)


def test_contacts():
    a = design()

    def same():
        return {k: k for k in a[0]}

    assert obstacle(a, design(6), same) == "within_panels"
    assert obstacle(a, a, lambda: {"a": "b", "b": "a", "c": "c"}) == "panel_map"
    loop = (a[0], [(("b", 0), ("b", 1), 1), (("a", 0), ("c", 0), 0)])
    assert obstacle(a, loop, same) == "incidence"
    assert obstacle(a, (a[0], []), same) == "stitches_more"


def test_paired_union():
    x = {"joint": 1, "fixed": {"cost": 2}, "relaxed": {"cost": 1}}
    z = opportunity([x, x], True)
    assert z["new_runs"] == z["mixed_target"] == z["fixed2"] == z["relaxed1"] == 1
    assert z["relax_only"] == 0
    z = opportunity([x, {"exact": 1, "free": 1, "joint": 1}], True)
    assert z["new_runs"] == z["fixed2"] == z["relaxed1"] == 0
