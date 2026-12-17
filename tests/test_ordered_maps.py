import pytest
from ordered_maps import alternatives, bounds, local_scores


def test_repeated_components_require_distinct_partners():
    l = (
        {"a": 2, "b": 2, "ignore": 3},
        [(("a", 0), ("a", 1), 1), (("b", 0), ("b", 1), 1)],
    )
    r = (
        {"x": 3, "y": 2, "other": 4},
        [(("x", 0), ("x", 2), 1), (("y", 0), ("y", 1), 1)],
    )
    bs = alternatives(l, r)
    assert len(bs) == 1 and len(bs[0]) == 2

    def flags(m):
        a, x = next(iter(m.items()))
        return [x[0] == "x", (a[0] == "a") == (x[0] == "x"), True]

    assert bounds(bs, flags) == [(0, 0), (1, 0), (1, 1)]
    with pytest.raises(ValueError):
        alternatives(l, (r[0], [(("x", 0), ("x", 2), 0), r[1][1]]))


def test_correct_geometry_and_program_need_the_same_map():
    l = ({"a": 3}, [(("a", 0), ("a", 2), 0)])
    r = ({"t": 2}, [(("t", 0), ("t", 1), 0)])
    a, b = ("a", 0), ("a", 2)
    x, y = ("t", 0), ("t", 1)

    def flags(m):
        return local_scores(
            m,
            [["gather", a, b, 1.2]],
            {a: 100, b: 120},
            {(x, y): ("gather", x, 1.2, 100)},
        )

    assert bounds(alternatives(l, r), flags) == [(1, 0), (1, 0), (0, 0)]


def test_release_and_repair_are_distinct():
    from audit_order_allocation import KEYS, compare

    blocked = dict.fromkeys(KEYS, 0)
    released = blocked | {"endpoint_any": 1}
    repaired = released | {"possible": 1}

    def case(x, y):
        return {"ordered": 1, "scores": {"interval": {"before": x, "after": y}}}

    g = [
        case(blocked, released),
        case(blocked, repaired),
        case(repaired, blocked),
        case(released, repaired),
        {"ordered": 0},
    ]
    z = compare(g, "interval")
    assert z["n"] == 5 and z["ordered"] == 4
    assert z["endpoint_any_gain"] == z["possible_gain"] == 2
    assert z["gain_from_blocked"] == z["loss_to_blocked"] == 1
