from experiments.structure.gather_motion_screen import combine, inspect, perfect, prev


def test_intersection_and_assignment():
    assert not combine([("a", 3), ("a", 4)])
    assert combine([("a", 3), ("b", 4)])
    assert combine([("a", 3), ("a", 2)])
    assert not perfect([[1, 0], [1, 0]])
    assert perfect([[1, 0], [1, 1]])


def test_reference_and_menu_have_distinct_length_tests():
    a, b = ("a", 0), ("b", 0)
    first = ["gather", 0, 1.54]
    better = ["gather", 0, 1.5]
    truth = {prev.pair(a, b): ("gather", a, 1.5, 100)}
    link = (a, b, a, b, (0, 0), first, [first, better])
    limits = {
        a: {"free": (149, 155), "fixed": (147, 148)},
        b: {"free": (100, 100), "fixed": (100, 100)},
    }
    r = inspect([link], truth, limits)
    assert r["fixed_current"] and r["fixed"] and not r["free_current"]
    limits[a]["fixed"] = (113, 120)
    r = inspect([link], truth, limits)
    assert r["fixed_reference"] and not r["fixed"] and r["free"]
    truth[prev.pair(a, b)] = ("gather", b, 1.5, 100)
    assert inspect([link], truth, limits) is None
