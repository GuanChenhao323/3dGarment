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
