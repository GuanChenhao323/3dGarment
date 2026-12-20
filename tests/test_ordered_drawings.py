import pytest
from audit_ordered_instructions import annotated, rings
from ordered_drawings import grade, relative, sew_key


def setup():
    a, b, c = ("a", 0), ("b", 1), ("c", 0)
    pairs = [(a, b, 0), (("b", 2), c, 1)]
    ref = ({"a": 3, "b": 4, "c": 5}, pairs)
    ops = [("gather", 1, 1.5), 0]
    truth = {(a, b): ("gather", b, 1.5, 100), (("b", 2), c): ("seam_equal", c, 0, 80)}
    goal = {s: rings(annotated(ref, truth=truth), s) for s in (True, False)}
    return ref, ops, goal


def test_stages_require_one_compatible_assignment():
    ref, ops, goal = setup()

    def check(x):
        return grade(ref, [x, 0], ref, goal)

    assert check(ops[0])["exact_full"] == 1
    assert check(("gather", 1, 1.55))["sewn_full"] == 0
    assert check(("gather", 0, 1.5))["sewn_donor"] == 0
    assert check(0)["sewn_kind"] == 0
    alt = ({**ref[0], "c": 6}, ref[1])
    z = grade(alt, ops, ref, goal)
    assert z["sewn_full"] == 1 and z["exact_order"] == 0
    assert sew_key(alt) == sew_key(ref)
    assert sew_key(({**ref[0], "d": 1}, ref[1])) != sew_key(ref)


def test_directed_coding_reorders_but_does_not_change_side():
    ref, ops, _ = setup()
    cmds = [["seam_equal", ["c", 0], ["b", 2]], ["gather", ["b", 1], ["a", 0], 1.5]]
    assert relative(ref, cmds) == ops
    with pytest.raises(ValueError):
        relative(ref, cmds[:1])
