from ordered_maps import bounds
from signed_lengths import FIELDS, compare, decision, signed


def test_full_maps_keep_unsewn_gaps():
    a = ({"x": 4, "y": 4}, [(("x", 0), ("y", 0), 0), (("x", 1), ("y", 2), 1)])
    blocks = signed(a, a)
    assert len(blocks) == 1 and len(blocks[0][0][0]) == 1
    assert all(k == v for k, v in blocks[0][0][0][0].items())


def test_direction_and_amount_need_same_assignment_as_lengths():
    a, b = ("x", 0), ("y", 0)
    truth = {(a, b): ("gather", a, 2.0, 100.0)}
    first = {a: 100.0, b: 200.0}
    ranges = {a: (90, 110), b: (190, 210)}
    ops = [["gather", a, b, 2.0]]
    outcomes = bounds(
        [[[[{a: a, b: b}, {a: b, b: a}]]]],
        lambda m: compare(m, ops, truth, first, ranges, first),
    )
    r = dict(zip(FIELDS, outcomes, strict=True))
    assert r["family"] == (1, 1)
    assert r["program"] == r["finish"] == r["endpoint"] == (1, 0)
    assert r["common"] == (0, 0)


def test_program_priority_and_tie_order():
    a = {"family": 37, "direction": 25, "program": 24, "common": 12}
    assert decision(49, a)["next"] == "family"
    a["program"] = 25
    assert decision(49, a)["next"] == "geometry"
    a["common"] = 16
    assert decision(49, a)["next"] == "rematch"
