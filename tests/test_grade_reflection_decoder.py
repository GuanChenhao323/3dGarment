from experiments.structure.grade_reflection_decoder import (
    check_conflicts,
    conflict_list,
)


def test_replacing_a_conflict_does_not_necessarily_restore_a_target():
    sizes = dict.fromkeys("abcde", 4)
    links = [("a", "d"), ("b", "c")]
    key = (("a", 0), ("b", 1), 1)
    obstruction = (("c", 2), ("e", 1), 1)
    x = (("c", 2), ("d", 3), 1)
    c = conflict_list((sizes, [(*key, 0), (*obstruction, 0)]), links)
    assert c == [(key, x)]
    old = check_conflicts(c, sizes, {key, obstruction}, {key})
    assert old["pending"] == 1 and old["resolved"] == 0
    z = check_conflicts(c, sizes, {key, x}, {key})
    assert z["resolved"] == z["both_kept"] == 1 and z["supported"] == 0
    assert check_conflicts(c, {}, set(), {key})["endpoint_gone"] == 1
    assert check_conflicts(c, sizes, {(*x[:2], 0)}, {x})["wrong_flip"] == 1
    assert check_conflicts(c, sizes, {x}, {x})["source_lost"] == 1
