import pytest
from activate_draft_ease import equation, requested, target

from sewable.check.seamline import seam_line_residual


def test_allowance_is_not_an_equality_requirement():
    a, b = ["a", 0], ["b", 0]
    e = ["ease", b, a, 0.05]
    flat = ["seam_equal", a, b]
    ops = {"reader": [flat], "mixed": [flat], "procedure": [e]}
    i = target(ops)
    assert i == 0 and requested(ops, i, "reader") is None
    saved = requested(ops, i, "procedure")
    cmd = equation(saved, i)[0]
    assert saved == [e] and e == ["ease", b, a, 0.05] and ops["mixed"] == [flat]
    assert cmd[1:3] == [b, a] and cmd[3] == 1.05
    assert seam_line_residual("ease", 200, 200, 0.05) == 0
    assert seam_line_residual(cmd[0], 200, 200, cmd[3]) > 3
    assert seam_line_residual(cmd[0], 210, 200, cmd[3]) == 0


def test_union_is_ordered_and_checks_all_sides():
    x = ["ease", ["a", 1], ["b", 1], 0.1]
    y = ["seam_equal", ["a", 0], ["b", 0]]
    ops = {key: [y, x] for key in ("mixed", "procedure", "reader")}
    assert target(ops) == 1
    ops["reader"] = [x, y]
    with pytest.raises(ValueError):
        target(ops)
    with pytest.raises(ValueError):
        equation([y], 0)


def test_export_cannot_repair_a_direction_error_by_matching_length():
    from compare_visible_repairs import pair
    from trace_draft_ease import counts

    a, b = ["a", 0], ["b", 1]
    y, z = ["y", 1], ["z", 2]
    op = ["ease", a, b, 0.1]
    key = pair(a, b)
    truth = {key: op, pair(y, z): ["seam_equal", y, z]}
    lines = {tuple(a): 220, tuple(b): 200, tuple(y): 190, tuple(z): 194}
    v = counts(lines, [op], 0, "mixed", truth, key, set())
    assert v["cap"] == 1 and v["all_other"] == 0 and v["harmed"] == 1
    lines[tuple(z)] = 190
    assert counts(lines, [op], 0, "mixed", truth, key, set())["complete"] == 1
    assert (
        counts(lines, [["ease", b, a, 0.1]], 0, "procedure", truth, key, set())["cap"]
        == 0
    )
    assert counts(lines, [op], 0, "repeat", truth, key, set())["cap"] == 1
