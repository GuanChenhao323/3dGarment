from boundary_bundles import compile_actions
from plan_caption_blocks import apply, blocks


def test_local_edit_and_guarded_self_stitch():
    j = {
        ("a",): (1, 0, 0),
        ("b",): (1, 0, 0),
        ("a", "b"): ((0, 0, 0),),
        ("d",): (1, 1, 0),
        ("d", "d"): ((0, 1, 1),),
    }
    c = {
        ("a",): (1, 0, 0),
        ("c",): (1, 0, 0),
        ("a", "c"): ((0, 0, 0),),
        ("d",): (1, 1, 0),
        ("d", "d"): ((0, 1, 0),),
    }
    s = {**j, ("b",): (1, 0, 0, 0), ("d", "d"): ((0, 1, 0),)}
    parts = blocks(j, c, s)
    assert len(parts) == 2 and sum(p["structural"] for p in parts) == 1
    assert apply(j, c, parts, "fine")["actions"] == compile_actions(j)
    assert apply(j, c, parts, "graph")["actions"] == compile_actions(
        {**c, ("d", "d"): ((0, 1, 1),)}
    )
    assert apply(j, c, blocks(j, c, j), "fine")["actions"] == compile_actions(c)
    assert apply(j, c, blocks(j, c, c), "graph")["actions"] == compile_actions(j)


def test_joint_global_limit_fallback():
    common = {("a",): (1, 1, 0), ("a", "a"): ((0, 1, 0),)}
    j = {**common, ("b",): (0,) * 170}
    c = {**common, ("c",): (0,) * 170}
    s = common
    v = apply(j, c, blocks(j, c, s), "graph")
    assert v["fallback"] == 1 and v["accepted"] == 1 and not v["imported"]
    assert v["actions"] == compile_actions(j)


def test_oracle_finds_non_parent_combination_and_impossible_target():
    from grade_caption_blocks import reach
    from score_anonymous_beam import shape

    base = {("a",): (1, 1, 0), ("a", "a"): ((0, 1, 1),)}
    x = {("b",): (0, 0, 0)}
    y = {("c",): (1, 1, 0), ("c", "c"): ((0, 1, 1),)}

    def target(d):
        return shape(compile_actions(d))

    r = reach(base | x, base | y, target(base | x | y))
    assert r["found"] and not r["unresolved"]
    assert r["actions"] == compile_actions(base | x | y)
    s = reach(base | x, base | y, target(base | x | y | {("d",): (0, 0, 0)}))
    assert not s["found"] and not s["unresolved"]


def test_neutral_exchange_can_restore_legal_length():
    from grade_caption_blocks import reach
    from score_anonymous_beam import shape

    common = {("a",): (1, 1, 0), ("a", "a"): ((0, 1, 1),)}
    j = {**common, ("b",): (0,) * 180, ("c",): (0, 0, 0)}
    c = {**common, ("b",): (0, 0, 0), ("d",): (0,) * 180}
    goal = shape(compile_actions({**c, ("c",): (0, 0, 0)}))
    r = reach(j, c, goal)
    assert r["found"] and r["neutral"] == 1 and r["mask"][1] == 1
