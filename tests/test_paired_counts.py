from plan_paired_counts import PAIRS, named, reuse


def test_reuse_requires_both_constraints():
    target = [1, 2]
    a = {"joint": [1, 0], "1": [0, 2]}
    assert reuse(0, 1, target, a) is None
    a["1"] = [1, 2]
    assert reuse(0, 1, target, a) == "1"
    a = {"joint": [0, 3], "0": [1, 2], "1": [1, 2]}
    assert reuse(0, 1, target, a) == "0"
    assert reuse(0, 1, target, {"joint": target}) == "joint"
    assert len(PAIRS) == 496 == len(set(PAIRS))


def test_signature_ignores_indices_and_flips_but_keeps_multiplicity():
    a = {("b",): (1, 1, 1), ("a",): (), ("b", "b"): ((0, 2, 0),)}
    b = {("b",): (1, 1, 0), ("b", "b"): ((0, 1, 1),)}
    assert named(a) == named(b)
    assert named(a) != named({**b, ("b", "b"): ((0, 1, 1), (2, 3, 1))})
