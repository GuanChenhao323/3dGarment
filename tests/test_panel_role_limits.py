from audit_panel_role_limits import compatible, fixed_levels
from compare_visible_repairs import pair


def test_one_matching_must_cover_every_parallel_edge():
    a = ("gather", True, 1.2, 160)
    b = ("gather", False, 1.5, 170)
    z = {"x": [a, b]}
    assert compatible(z, {"y": [b, a]}) == 4
    assert compatible(z, {"y": [a, ("gather", False, 1.8, 200)]}) == 3
    assert compatible(z, {"y": [a, a]}) == 2
    assert compatible(z, {"y": [a, ("ease", False, 0.04, 160)]}) == 1
    assert compatible(z, {None: [b, a]}) == 0


def test_loop_requires_actual_direction_on_fixed_endpoints():
    a, b = ["A", 0], ["A", 1]
    x, y = ["X", 1], ["X", 0]
    truth = {pair(a, b): ("ease", tuple(b), 0.03, 125)}
    link = [{"gt": [a, b]}]
    assert fixed_levels(truth, [["ease", x, y, 0.03]], link, [(x, y, True)], ["A"]) == {
        "A": 2
    }
    assert fixed_levels(truth, [["ease", y, x, 0.03]], link, [(x, y, True)], ["A"]) == {
        "A": 4
    }
