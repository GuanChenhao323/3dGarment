from score_stitch_program import parse_output
from screen_panel_edits import accepts, counts, keys, ratios, resize, verify

from sewable.gen.stitch_program import compact, expand
from tests.test_stitch_program import panels


def test_screen_has_a_direction_and_a_fixed_parent():
    obj = panels()
    p = parse_output(compact(obj), "geometry")[0]
    equal = expand(obj, [0, 0, 0])
    ease = expand(obj, [0, ["ease", 0, 0.05], 0])
    cases = verify(p, {"separate": equal, "interval": ease}, ease)
    assert len(cases) == 8
    assert counts(cases, "interval") == [0, 0, 0]
    assert counts(cases, "separate") == [0, 2, 2]
    assert counts(cases, "proportional") == [0, 2, 2]
    assert len(keys(equal)) == 3
    q = resize(p, "a", 0, 1)
    assert q.panels["a"].vertices[0, 0] == -2.5
    assert p.panels["a"].vertices[0, 0] == 0
    p.panels["a"].vertices[:, 0] *= 10
    p.panels["a"].sync_edges()
    assert resize(p, "a", 0, -1).panels["a"].vertices[0, 0] == 10


def test_proportional_keeps_the_longer_side_and_exact_tolerance():
    a = ("a", 1)
    b = ("b", 3)
    ops = ratios([(a, b)], {a: 100, b: 150})
    assert ops == [["gather", b, a, 1.5]]
    assert accepts(ops, {a: 103, b: 150})
    assert not accepts(ops, {a: 103.001, b: 150})
